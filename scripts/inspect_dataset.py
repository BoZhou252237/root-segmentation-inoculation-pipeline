"""Inspect the downloaded ChronoRoot data: pairs, class counts, orientation overlay.

    uv run python scripts/inspect_dataset.py --data data/chronoroot
Run this first: it shows whether class ids and mask orientation match what the code assumes.
Writes outputs/inspect_overlay.png (git-ignored).
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rootpipe.data import align_mask, discover_pairs, load_mask
from rootpipe.preprocessing import load_gray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/chronoroot")
    ap.add_argument("--sample", type=int, default=60, help="how many pairs to scan (spread evenly)")
    ap.add_argument("--show", type=int, default=3, help="how many overlays to draw")
    args = ap.parse_args()

    pairs = discover_pairs(args.data)
    folders = Counter(p[0].parent.relative_to(args.data).as_posix() for p in pairs)
    print(f"{len(pairs)} image/mask pairs in {len(folders)} folders under {args.data}")
    for folder, n in folders.most_common(10):
        print(f"  {n:4d}  {folder}")
    if not pairs:
        print("No pairs found. Check file names with: find", args.data, "| head")
        return

    step = max(1, len(pairs) // args.sample)
    rows, shapes, class_images = [], Counter(), Counter()
    for img_path, mask_path in pairs[::step]:
        raw = load_mask(mask_path)
        vals, counts = np.unique(raw, return_counts=True)
        d = dict(zip(vals.tolist(), counts.tolist()))
        rows.append((img_path, mask_path, d))
        shapes[raw.shape] += 1
        for v in d:
            class_images[v] += 1
    print(f"\nscanned {len(rows)} pairs; mask shapes: {dict(shapes)}")
    print("number of scanned masks containing each class value:", dict(sorted(class_images.items())))

    # draw the masks with the most root pixels (classes 1 and 2), or the most foreground if none
    def roots(d):
        return d.get(1, 0) + d.get(2, 0)

    best = sorted(rows, key=lambda r: (roots(r[2]), sum(v for k, v in r[2].items() if k)), reverse=True)[: args.show]
    fig, axes = plt.subplots(1, len(best), figsize=(6 * len(best), 5), squeeze=False)
    for ax, (img_path, mask_path, d) in zip(axes[0], best):
        gray = load_gray(img_path)
        mask = align_mask(load_mask(mask_path), gray.shape)
        print(img_path.relative_to(args.data), "| image", gray.shape, "| values", d)
        ax.imshow(gray, cmap="gray")
        ax.imshow(np.ma.masked_equal(mask, 0), cmap="tab10", alpha=0.6, interpolation="nearest", vmin=0, vmax=9)
        ax.set_title(str(img_path.relative_to(args.data)), fontsize=7)
        ax.axis("off")
    Path("outputs").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig("outputs/inspect_overlay.png", dpi=90)
    print("saved outputs/inspect_overlay.png - check that the colours sit on the roots")


if __name__ == "__main__":
    main()
