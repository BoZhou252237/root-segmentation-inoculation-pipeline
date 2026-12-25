"""Find where each plant starts on a plate, for one or several rows of plants.

A main root has a free upper end (where the hypocotyl was) with the root running DOWNWARD from it.
Lateral roots hang off a main root, so their upper end is a junction, not a free end. So:

1. skeletonize the root mask and find skeleton end points,
2. keep end points whose root runs downward from them ("top ends"; lateral tips are bottom ends),
3. group the top ends into rows by their height (a plate can have one or several rows of plants),
4. inside a row, merge top ends that are close together into one plant.

All distances are fractions of the image width, so the same settings work at any resolution.
Coordinates are (x, y) = (column, row).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import disk
from skimage.morphology import remove_small_objects, skeletonize

_K8 = np.ones((3, 3), int)
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _trace_down(skel, start, steps):
    """Follow the skeleton from an end point for up to `steps` pixels, stopping at a junction.

    Returns (pixels walked, dy, dx) from the end point to where the walk stopped.
    """
    h, w = skel.shape
    prev, cur, n = None, start, 0
    while n < steps:
        nxt = []
        for dy, dx in _OFFSETS:
            y, x = cur[0] + dy, cur[1] + dx
            if 0 <= y < h and 0 <= x < w and skel[y, x] and (y, x) != prev and (y, x) != cur:
                nxt.append((y, x))
        if len(nxt) != 1:  # dead end or junction
            break
        prev, cur, n = cur, nxt[0], n + 1
    return n, cur[0] - start[0], cur[1] - start[1]


def top_ends(root_mask, trace_frac=0.012, min_down=0.7):
    """(x, y) of skeleton end points from which the root runs downward.

    trace_frac : length of root followed from each end point, as a fraction of the image width
    min_down   : the followed stretch must go down by at least this fraction of its length
    """
    root = root_mask > 0
    width = root.shape[1]
    trace = max(12, int(trace_frac * width))
    root = remove_small_objects(root, max_size=trace * 3) if _has_max_size() else remove_small_objects(root, min_size=trace * 3)
    skel = skeletonize(root)
    nb = ndi.convolve(skel.astype(int), _K8, mode="constant") - skel.astype(int)
    out = []
    for y, x in np.argwhere(skel & (nb == 1)):
        n, dy, dx = _trace_down(skel, (y, x), trace)
        if n >= trace * 0.6 and dy >= min_down * n:
            out.append((int(x), int(y)))
    return out


def _has_max_size():
    import inspect

    return "max_size" in inspect.signature(remove_small_objects).parameters


def _group_1d(values, gap):
    """Indices of `values` grouped so that neighbours in sorted order are less than `gap` apart."""
    order = np.argsort(values)
    groups, current = [], [int(order[0])]
    for i, j in zip(order[:-1], order[1:]):
        if values[j] - values[i] > gap:
            groups.append(current)
            current = []
        current.append(int(j))
    groups.append(current)
    return groups


def detect_plant_starts(root_mask, row_gap_frac=0.04, min_sep_frac=0.02, min_row_frac=0.3, max_plants=40):
    """Plant start positions, left to right within each row, rows top to bottom.

    row_gap_frac : top ends whose heights differ by less than this fraction of the image height
                   belong to the same row
    min_sep_frac : top ends in one row closer than this fraction of the image width are one plant
    min_row_frac : drop rows with fewer than this fraction of the largest row's top ends (noise)
    returns      : list of (x, y, row_index)
    """
    ends = top_ends(root_mask)
    if not ends:
        return []
    h, w = root_mask.shape
    pts = np.array(ends, float)
    rows = [g for g in _group_1d(pts[:, 1], row_gap_frac * h)]
    biggest = max(len(g) for g in rows)
    rows = [g for g in rows if len(g) >= max(2, min_row_frac * biggest)] or [max(rows, key=len)]
    rows.sort(key=lambda g: pts[g, 1].mean())

    starts = []
    for r, g in enumerate(rows):
        row_pts = pts[g]
        for cluster in _group_1d(row_pts[:, 0], min_sep_frac * w):
            c = row_pts[cluster]
            top = c[c[:, 1].argmin()]  # highest end of the cluster
            starts.append((int(round(c[:, 0].mean())), int(top[1]), r))
    starts.sort(key=lambda s: (s[2], s[0]))
    return starts[:max_plants]


def labels_from_starts(root_mask, starts, radius_frac=0.006):
    """Label image (0 = background, k = plant k) with a small disk at every start, for split_roots."""
    h, w = root_mask.shape
    radius = max(5, int(radius_frac * w))
    labels = np.zeros((h, w), np.int32)
    for k, (x, y, *_) in enumerate(starts, start=1):
        rr, cc = disk((y, x), radius, shape=(h, w))
        labels[rr, cc] = k
    return labels


def plant_labels(root_mask, seed_mask=None, **kwargs):
    """Plant label image for a plate with one or more rows of plants.

    If a seed mask is given (e.g. ground truth), its blobs mark the plants. Otherwise plants are
    found from the root mask alone with detect_plant_starts.
    """
    if seed_mask is not None and (seed_mask > 0).any():
        lab, n = ndi.label(seed_mask > 0, structure=_K8)
        centers = ndi.center_of_mass(seed_mask > 0, lab, range(1, n + 1))
        sizes = ndi.sum(seed_mask > 0, lab, range(1, n + 1))
        starts = [(int(c[1]), int(c[0]), 0) for c, s in zip(centers, sizes) if s >= 20]
    else:
        starts = detect_plant_starts(root_mask, **kwargs)
    return labels_from_starts(root_mask, starts), starts


def flag_cut_tips(tips_xy, starts_xy, max_dist):
    """Flag tips that end close to the start of a *different* plant.

    A root that grows into the next row's seedlings is cut where the two meet, so a tip that ends
    next to another plant's start is probably not the real tip.

    tips_xy, starts_xy : (N, 2) arrays of (x, y), one row per plant, in the same order
    returns            : (N,) bool array, True = tip may be cut
    """
    tips = np.asarray(tips_xy, float).reshape(-1, 2)
    starts = np.asarray(starts_xy, float).reshape(-1, 2)
    flags = np.zeros(len(tips), bool)
    for i, t in enumerate(tips):
        d = np.hypot(starts[:, 0] - t[0], starts[:, 1] - t[1])
        d[i] = np.inf  # a plant's own start does not count
        flags[i] = bool(d.min() <= max_dist) if len(d) > 1 else False
    return flags
