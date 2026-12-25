"""Split one full root mask into one mask per plant.

Each root pixel is given to the plant region that reaches it first through the mask
(a geodesic "nearest plant"), so roots that touch or cross are still separated.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.morphology import disk, remove_small_objects
from skimage.segmentation import watershed


def split_roots(root_mask, plant_labels, min_size=50, close_radius=2, x_stretch=3):
    """Split a root mask into one mask per plant.

    root_mask    : (H, W) array, root pixels > 0
    plant_labels : (H, W) int array, 0 = background, k > 0 = region of plant k
    x_stretch    : sideways steps count this many times as much as steps down, so a plant keeps
                   its own roots instead of losing them to a neighbour whose laterals cross over
    returns      : {plant_id: (H, W) uint8 mask with values 0/255}
    """
    if root_mask.shape != plant_labels.shape:
        raise ValueError(f"mask {root_mask.shape} and labels {plant_labels.shape} must have the same size")
    root = root_mask > 0
    if close_radius:
        root = ndi.binary_closing(root, structure=disk(close_radius))  # bridge tiny gaps
    try:  # scikit-image >= 0.26 renamed min_size to max_size
        root = remove_small_objects(root, max_size=min_size)
    except TypeError:
        root = remove_small_objects(root, min_size=min_size)

    markers = plant_labels.astype(np.int32)
    plant_ids = [int(p) for p in np.unique(markers) if p != 0]
    if not plant_ids:
        return {}

    region = root | (markers > 0)
    r_s = np.repeat(region, x_stretch, axis=1)
    m_s = np.repeat(markers, x_stretch, axis=1)
    assigned = watershed(np.zeros(r_s.shape, np.uint8), m_s, mask=r_s, connectivity=2)
    assigned = assigned[:, x_stretch // 2 :: x_stretch]

    # Root pieces that no plant could reach (a gap in the mask cut them off) go to the plant whose
    # assigned root is closest to them. The closest single pixel decides, so a fragment below a
    # broken root goes back to that root and not to a neighbour with a nearer plant start.
    orphan = root & (assigned == 0)
    if orphan.any():
        dist, (iy, ix) = ndi.distance_transform_edt(assigned == 0, return_indices=True)
        comp, n = ndi.label(orphan, structure=np.ones((3, 3)))
        for c in range(1, n + 1):
            sel = comp == c
            if sel.sum() < min_size:
                continue
            ys, xs = np.nonzero(sel)
            k = int(dist[ys, xs].argmin())
            assigned[sel] = assigned[iy[ys[k], xs[k]], ix[ys[k], xs[k]]]

    return {pid: ((assigned == pid) & root).astype(np.uint8) * 255 for pid in plant_ids}


def plant_labels_from_masks(root_mask, seed_mask=None, shoot_mask=None, max_plants=5, profile_band=350,
                            marker_band=150, half_width=90, min_dist=200, min_blob=200):
    """Find where each plant starts and return a label image (0 = background, 1..N left to right).

    Plants are located from peaks in the horizontal profile of the top of the root mask. Optional
    seed or shoot masks refine the start position of each plant.
    """
    root = root_mask > 0
    lab, n = ndi.label(root, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(root.shape, np.int32)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    root = (sizes >= min_blob)[lab]
    if not root.any():
        return np.zeros(root.shape, np.int32)
    y0 = np.flatnonzero(root.any(1))[0]
    prof = ndi.gaussian_filter1d(root[y0 : y0 + profile_band].sum(0).astype(float), 20)
    peaks, _ = find_peaks(prof, distance=min_dist, height=0.15 * prof.max())
    centers = [(int(p), float(prof[p]), None) for p in peaks]

    if seed_mask is not None and (seed_mask > 0).any():
        sl, sn = ndi.label(seed_mask > 0, structure=np.ones((3, 3)))
        for k in range(1, sn + 1):
            blob = sl == k
            if blob.sum() < 20:
                continue
            sx = int(np.nonzero(blob)[1].mean())
            near = [i for i, c in enumerate(centers) if abs(c[0] - sx) < 150]
            if near:
                i = near[0]
                centers[i] = (centers[i][0], centers[i][1], blob if centers[i][2] is None else centers[i][2] | blob)
            else:
                centers.append((sx, float(blob.sum()), blob))

    if shoot_mask is not None and (shoot_mask > 0).any():
        hl, hn = ndi.label(shoot_mask > 0, structure=np.ones((3, 3)))
        for k in range(1, hn + 1):
            blob = hl == k
            if blob.sum() < 3000:
                continue
            xs_ = np.nonzero(blob)[1]
            if xs_.max() - xs_.min() > 650:  # merged rosettes are skipped
                continue
            sx = int(xs_.mean())
            near = [i for i, c in enumerate(centers) if abs(c[0] - sx) < 350]
            if near:
                i = min(near, key=lambda j: abs(centers[j][0] - sx))
                centers[i] = (sx, centers[i][1], centers[i][2])
            else:
                centers.append((sx, float(blob.sum()), None))

    centers = sorted(sorted(centers, key=lambda c: -c[1])[:max_plants], key=lambda c: c[0])
    labels = np.zeros(root.shape, np.int32)
    width = root.shape[1]
    for k, (cx, _, blob) in enumerate(centers, start=1):
        x1, x2 = max(0, cx - half_width), min(width, cx + half_width)
        sub = root[:, x1:x2]
        rows = np.flatnonzero(sub.any(1))
        m = np.zeros(root.shape, bool)
        if len(rows):
            ys = rows[0]
            m[ys : ys + marker_band, x1:x2] = sub[ys : ys + marker_band]
        if blob is not None:
            m |= blob
        labels[m & (labels == 0)] = k
    return labels
