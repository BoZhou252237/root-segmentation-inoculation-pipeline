"""Synthetic plates for demos and tests (no real data needed)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import disk, line


def make_demo(h=700, w=900, seeds=((150, 40), (450, 40), (750, 40))):
    """Synthetic dish with wavy primary roots, laterals, one crossing root and speckle noise.

    Returns
    -------
    root   : (h, w) uint8 mask, 0/255
    labels : (h, w) int32 plant regions (0 = background, k = plant k)
    truth  : {plant_id: (primary_length_px, tip_x, tip_y)}
    """
    root = np.zeros((h, w), bool)
    labels = np.zeros((h, w), np.int32)
    truth = {}
    rng = np.random.default_rng(42)
    for k, (sx, sy) in enumerate(seeds, start=1):
        rr, cc = disk((sy, sx), 22, shape=(h, w))
        labels[rr, cc] = k
        length = 0.0
        x, y = float(sx), float(sy)
        for step in range(20):
            nx_, ny_ = x + 8 * np.sin(step / 3 + k), y + 20 + k * 3
            rr, cc = line(int(y), int(x), int(ny_), int(nx_))
            root[rr, cc] = True
            length += np.hypot(nx_ - x, ny_ - y)
            x, y = nx_, ny_
            if step in (6, 12, 17):  # lateral root
                dx = 20 * (1 if step % 12 == 6 else -1)
                rr, cc = line(int(y), int(x), int(y + 25), int(x + dx))
                root[rr, cc] = True
        truth[k] = (length, int(x), int(y))
    # a lateral of plant 1 reaches into the territory of plant 2
    rr, cc = line(250, 160, 270, 400)
    root[rr, cc] = True
    # speckle noise
    for _ in range(30):
        yy, xx = rng.integers(100, h - 5), rng.integers(5, w - 5)
        root[yy, xx] = True
    root = ndi.binary_dilation(root, iterations=2)
    return (root * 255).astype(np.uint8), labels, truth


def synthetic_plate(size=256, n_plants=3, seed=0):
    """A noisy grey-scale plate image and its binary root mask, for smoke-testing the training loop.

    Roots are dark curved lines on a bright, unevenly lit background (like infrared plate images).
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros((size, size), bool)
    for k in range(n_plants):
        x = float(rng.uniform(0.15, 0.85) * size)
        y = float(rng.uniform(0.02, 0.1) * size)
        phase = rng.uniform(0, 6)
        for step in range(int(size / 8)):
            nx_ = float(np.clip(x + 5 * np.sin(step / 3 + phase), 1, size - 2))
            ny_ = min(y + 8, size - 1)
            rr, cc = line(int(y), int(x), int(ny_), int(nx_))
            mask[rr, cc] = True
            if step % 7 == 3:  # lateral root
                dx = int(rng.choice([-1, 1]) * rng.integers(10, 25))
                rr, cc = line(int(ny_), int(nx_), min(int(ny_) + 12, size - 1), int(np.clip(nx_ + dx, 0, size - 1)))
                mask[rr, cc] = True
            x, y = nx_, ny_
    mask = ndi.binary_dilation(mask, iterations=1)
    yy, xx = np.mgrid[0:size, 0:size]
    background = 170 + 25 * (xx / size - 0.5) + 15 * (yy / size - 0.5)  # uneven illumination
    image = background - 70 * mask + rng.normal(0, 6, (size, size))
    return np.clip(image, 0, 255).astype(np.uint8), mask.astype(np.uint8)


def make_grid_demo(h=900, w=1400, rows=2, per_row=8, seed=7):
    """Synthetic plate with several rows of plants (like the multi-row plates of the public dataset).

    Each plant is a wavy, free-standing main root with a few laterals; roots of the upper row run
    down past the start of the next row. Returns (root mask 0/255, truth) where truth is a list of
    dicts with the plant's start (x, y), tip (x, y), row index and primary length in pixels.
    """
    rng = np.random.default_rng(seed)
    root = np.zeros((h, w), bool)
    truth = []
    row_ys = [int(60 + r * (h - 420) / max(rows - 1, 1)) for r in range(rows)]
    spacing = (w - 120) / per_row
    for r, y0 in enumerate(row_ys):
        for k in range(per_row):
            x0 = 60 + spacing * (k + 0.5) + (spacing * 0.25 if r % 2 else 0) + rng.uniform(-8, 8)
            x, y, length, phase = float(x0), float(y0 + rng.uniform(-6, 6)), 0.0, rng.uniform(0, 6)
            start = (int(x), int(y))
            for step in range(int(rng.integers(14, 20))):
                nx_ = float(np.clip(x + 7 * np.sin(step / 3 + phase), 2, w - 3))
                ny_ = min(y + 22, h - 2)
                rr, cc = line(int(y), int(x), int(ny_), int(nx_))
                root[rr, cc] = True
                length += float(np.hypot(nx_ - x, ny_ - y))
                x, y = nx_, ny_
                if step in (5, 10, 14):  # lateral roots grow down and sideways
                    dx = int(rng.choice([-1, 1]) * rng.integers(15, 30))
                    rr, cc = line(int(y), int(x), min(int(y) + 28, h - 1), int(np.clip(x + dx, 0, w - 1)))
                    root[rr, cc] = True
            truth.append({"start": start, "tip": (int(x), int(y)), "row": r, "length": length})
    root = ndi.binary_dilation(root, iterations=2)
    return (root * 255).astype(np.uint8), truth
