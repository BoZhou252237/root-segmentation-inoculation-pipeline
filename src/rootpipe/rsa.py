"""Root system architecture (RSA) extraction for ONE plant.

Method
1. Skeletonize the mask to 1-pixel centrelines and prune tiny side twigs.
2. Join skeleton pieces separated by small gaps when the join runs downward (like a root continuing).
3. Build a graph: nodes = junctions and endpoints, edges = branches (length in pixels).
4. Start at the highest skeleton node in a narrow column around the plant's seed x.
5. The primary root is picked among the tips that reach (almost) the deepest point: the one whose
   path has the fewest sharp turns (> 45 degrees) at its forks. A side root has to turn off the
   main root, so it loses even when it ends up just as deep.
6. Other branches get an order: 2 = attached to the primary root, 3 = attached to a 2, and so on.

Coordinates are (row, col) pairs in the pixels of the input mask.
"""

from __future__ import annotations

from collections import deque

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from skan import Skeleton, summarize
from skimage.draw import line as _draw_line
from skimage.morphology import remove_small_holes, skeletonize

_K8 = np.ones((3, 3), int)


def _neighbour_count(skel):
    return ndi.convolve(skel.astype(int), _K8, mode="constant") - skel.astype(int)


def prune_spurs(skel, min_len=10, iterations=2):
    """Remove short side twigs (junction -> endpoint branches shorter than min_len)."""
    skel = skel.copy()
    for _ in range(iterations):
        if skel.sum() < 3:
            break
        sk = Skeleton(skel)
        df = summarize(sk, separator="-")
        nb = _neighbour_count(skel)
        removed = False
        for i, row in df.iterrows():
            if row["branch-type"] != 1 or row["branch-distance"] >= min_len:
                continue
            coords = sk.path_coordinates(i)
            ends = [tuple(coords[0]), tuple(coords[-1])]
            if nb[ends[0]] == 1:  # keep the junction end, drop the endpoint end
                drop = coords[:-1]
            elif nb[ends[1]] == 1:
                drop = coords[1:]
            else:
                continue
            skel[drop[:, 0], drop[:, 1]] = False
            removed = True
        if not removed:
            break
        skel = skeletonize(skel)
    return skel


def bridge_gaps(skel, max_gap=120, min_piece=15):
    """Join skeleton pieces separated by a small gap.

    An end point is joined to the nearest pixel of another piece if they are closer than max_gap,
    the other piece lies below it and the join runs more downward than sideways.
    Tiny specks (< min_piece px) are never used as bridges.
    """
    skel = skel.copy()
    for _ in range(4):
        lab, n = ndi.label(skel, structure=_K8)
        if n < 2:
            break
        sizes = np.bincount(lab.ravel())
        nb = _neighbour_count(skel)
        ends = np.argwhere(skel & (nb == 1))
        pts = np.argwhere(skel)
        best = None
        for r, c in ends:
            if sizes[lab[r, c]] < min_piece:
                continue
            other = (lab[pts[:, 0], pts[:, 1]] != lab[r, c]) & (pts[:, 0] > r)
            if not other.any():
                continue
            q = pts[other]
            d = np.hypot(q[:, 0] - r, q[:, 1] - c)
            j = d.argmin()
            if d[j] > max_gap or sizes[lab[q[j][0], q[j][1]]] < min_piece:
                continue
            if abs(q[j][0] - r) < abs(q[j][1] - c):  # more sideways than downward
                continue
            if best is None or d[j] < best[0]:
                best = (d[j], (r, c), tuple(q[j]))
        if best is None:
            break
        rr, cc = _draw_line(best[1][0], best[1][1], best[2][0], best[2][1])
        skel[rr, cc] = True
    return skel


def _path_length(coords):
    return float(np.linalg.norm(np.diff(coords, axis=0), axis=1).sum()) if len(coords) > 1 else 0.0


def _oriented(sk, graph, a, b):
    """Pixel coordinates of the branch a -> b, starting at node a."""
    c = sk.path_coordinates(graph[a][b]["idx"])
    return c if tuple(c[0]) == tuple(sk.coordinates[a]) else c[::-1]


def _turning(graph, sk, path, k=40):
    """(number of sharp forks, root-sum-square of all turning angles) along a path."""
    angs = []
    for a, b, c_ in zip(path[:-2], path[1:-1], path[2:]):
        if graph.degree(b) < 3:
            continue
        e1, e2 = _oriented(sk, graph, a, b), _oriented(sk, graph, b, c_)
        d1 = e1[-1] - e1[max(0, len(e1) - 1 - k)]
        d2 = e2[min(k, len(e2) - 1)] - e2[0]
        n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if n1 and n2:
            angs.append(np.degrees(np.arccos(np.clip(d1 @ d2 / (n1 * n2), -1, 1))))
    angs = np.array(angs)
    return int((angs > 45).sum()), float(np.sqrt((angs**2).sum()))


def _trim_start(primary, window=30, max_trim=150, max_climb=80):
    """Clean the start of the primary root: drop an initial climb and short sideways stubs."""
    if primary[0, 0] - primary[:, 0].min() > max_climb:
        primary = primary[int(np.argmin(primary[:, 0])) :]
    i, trimmed = 0, 0.0
    while i + window < len(primary) and trimmed < max_trim:
        d = primary[i + window] - primary[i]
        if abs(d[1]) <= abs(d[0]):
            break
        trimmed += float(np.linalg.norm(primary[i + 1] - primary[i]))
        i += 1
    return primary[i:]


def extract_rsa(mask, seed_xy=None, start_mode="column", spur_len=10, depth_tol=0.95, hole_area=400,
                column_halfwidth=120, max_gap=120, max_trim=150):
    """Root system architecture of one plant.

    mask       : (H, W) array, root > 0
    seed_xy    : (x, y) of the plant start, used by start_mode "column" and "seed"
    start_mode : "column" (highest node near seed x), "seed" (node closest to seed), "top" (top-most node)
    returns    : dict (primary_coords, primary_length_px, tip_x, tip_y, start_x, start_y, branches, ...)
                 or None if there is no usable skeleton
    """
    try:  # scikit-image >= 0.26 renamed area_threshold to max_size
        filled = remove_small_holes(mask > 0, max_size=hole_area)
    except TypeError:
        filled = remove_small_holes(mask > 0, area_threshold=hole_area)
    skel = skeletonize(filled)
    skel = prune_spurs(skel, min_len=spur_len)
    skel = bridge_gaps(skel, max_gap=max_gap)
    if skel.sum() < 3:
        return None
    sk = Skeleton(skel)
    df = summarize(sk, separator="-")
    if len(df) == 0:
        return None

    graph = nx.Graph()
    for i, r in df.iterrows():
        u, v, w = int(r["node-id-src"]), int(r["node-id-dst"]), float(r["branch-distance"])
        if u == v:
            continue
        if graph.has_edge(u, v) and graph[u][v]["weight"] <= w:
            continue
        graph.add_edge(u, v, weight=w, idx=i)
    if graph.number_of_edges() == 0:
        return None

    comp = max(nx.connected_components(graph),
               key=lambda c: sum(d["weight"] for *_, d in graph.subgraph(c).edges(data=True)))
    nodes = np.array(sorted(comp))
    xy = sk.coordinates[nodes]  # (row, col)
    in_column = None if seed_xy is None else np.abs(xy[:, 1] - seed_xy[0]) <= column_halfwidth
    if start_mode == "seed" and seed_xy is not None:
        d = np.hypot(xy[:, 1] - seed_xy[0], xy[:, 0] - seed_xy[1])
        start = int(nodes[d.argmin()])
    elif start_mode == "column" and in_column is not None and in_column.any():
        start = int(nodes[in_column][xy[in_column, 0].argmin()])
    else:
        start = int(nodes[xy[:, 0].argmin()])

    _, paths = nx.single_source_dijkstra(graph, start, weight="weight")
    tips = [n for n in comp if graph.degree(n) == 1 and n != start]
    if not tips:
        return None
    r_start = sk.coordinates[start][0]
    depth = {n: sk.coordinates[n][0] - r_start for n in tips}
    deepest = max(depth.values())
    cands = [n for n in tips if depth[n] >= deepest - (1 - depth_tol) * abs(deepest)] or [max(tips, key=depth.get)]
    tip = min(cands, key=lambda n: _turning(graph, sk, paths[n]))
    path = paths[tip]

    pieces = []
    for a, b in zip(path[:-1], path[1:]):
        c = sk.path_coordinates(graph[a][b]["idx"])
        if tuple(c[0]) != tuple(sk.coordinates[a]):
            c = c[::-1]
        pieces.append(c if not pieces else c[1:])
    primary = _trim_start(np.vstack(pieces), max_trim=max_trim)

    # branch orders: 1 = primary, 2 = attached to primary, 3 = attached to a 2, ...
    order, node_order = {}, {n: 1 for n in path}
    for a, b in zip(path[:-1], path[1:]):
        order[frozenset((a, b))] = 1
    queue = deque(path)
    while queue:
        u = queue.popleft()
        for v in graph[u]:
            e = frozenset((u, v))
            if e in order:
                continue
            order[e] = node_order[u] + 1
            if v not in node_order:
                node_order[v] = order[e]
                queue.append(v)

    branches = []
    for e, o in order.items():
        a, b = tuple(e)
        idx = graph[a][b]["idx"]
        c = sk.path_coordinates(idx)
        branches.append({"branch_id": int(idx), "order": o, "length_px": _path_length(c),
                         "start_xy": (int(c[0][1]), int(c[0][0])),
                         "end_xy": (int(c[-1][1]), int(c[-1][0])), "coords": c})
    branches.sort(key=lambda b: (b["order"], -b["length_px"]))

    return {"primary_coords": primary,
            "primary_length_px": _path_length(primary),
            "tip_x": int(primary[-1][1]), "tip_y": int(primary[-1][0]),
            "start_x": int(primary[0][1]), "start_y": int(primary[0][0]),
            "n_branches": len(branches), "branches": branches}


def plot_rsa(mask, rsa, ax=None, title=None):
    """Draw branches by order, the primary root in red, its start (green) and tip (blue)."""
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    ax.imshow(mask > 0, cmap="gray_r", alpha=0.35)
    cmap = plt.get_cmap("tab10")
    for b in rsa["branches"]:
        c = b["coords"]
        ax.plot(c[:, 1], c[:, 0], color=cmap(b["order"] - 1), lw=1.2 if b["order"] > 1 else 3)
    p = rsa["primary_coords"]
    ax.plot(p[:, 1], p[:, 0], color="red", lw=2.5)
    ax.scatter([rsa["start_x"]], [rsa["start_y"]], c="lime", s=40, zorder=5, label="start")
    ax.scatter([rsa["tip_x"]], [rsa["tip_y"]], c="blue", s=40, zorder=5, label="primary tip")
    ax.set_title(title or f"{rsa['n_branches']} branches, primary {rsa['primary_length_px']:.0f} px")
    ax.legend(loc="lower right", fontsize=7)
    ax.axis("off")
