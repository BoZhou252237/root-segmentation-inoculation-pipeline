"""Full pipeline on one image: segment roots -> find plants -> split roots per plant -> primary root and tip.

    uv run python scripts/run_pipeline.py --checkpoint models/rootnet.pt --image path/to/plate.png --scale 1.0

Writes outputs/primary_roots.csv (coordinates in pixels of the input image) and
outputs/pipeline_overlay.png (green = plant start, red = primary root, blue = tip).
Use the same --scale that the model was trained with.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rootpipe.infer import load_checkpoint, predict_probability
from rootpipe.plants import plant_labels
from rootpipe.preprocessing import flatten_illumination, load_gray
from rootpipe.rsa import extract_rsa
from rootpipe.split_roots import split_roots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--scale", type=float, default=0.5, help="must match the scale used in training")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-length", type=float, default=0.04,
                    help="drop plants whose primary root is shorter than this fraction of the image height")
    args = ap.parse_args()

    gray = load_gray(args.image)
    h, w = gray.shape
    small = cv2.resize(gray, (int(w * args.scale), int(h * args.scale)), interpolation=cv2.INTER_AREA)
    flat = flatten_illumination(small)
    prob = predict_probability(load_checkpoint(args.checkpoint), flat)
    root = (prob > args.threshold).astype(np.uint8) * 255

    labels, starts = plant_labels(root)  # one or several rows of plants
    min_len_px = args.min_length * root.shape[0]
    rows, drawn, dropped = [], [], 0
    for (sx, sy, row), (pid, mask) in zip(starts, split_roots(root, labels).items()):
        rsa = extract_rsa(mask, seed_xy=(sx, sy), start_mode="seed")
        if rsa is None or rsa["primary_length_px"] < min_len_px:
            dropped += 1
            continue
        drawn.append((pid, sx, sy, rsa))
        rows.append({"plant": pid, "row": row, "start_x": sx / args.scale, "start_y": sy / args.scale,
                     "primary_length_px": rsa["primary_length_px"] / args.scale,
                     "tip_x": rsa["tip_x"] / args.scale, "tip_y": rsa["tip_y"] / args.scale})
    df = pd.DataFrame(rows)
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/primary_roots.csv", index=False)
    print(df.to_string(index=False) if len(df) else "no plants found")
    print(f"\n{len(df)} plants kept, {dropped} dropped (primary root shorter than {args.min_length:.0%} of image height)")

    fig, ax = plt.subplots(figsize=(16, 12))
    ax.imshow(small, cmap="gray")
    ax.imshow(np.ma.masked_equal(root, 0), cmap="cool", alpha=0.35, vmin=0, vmax=255)
    for pid, sx, sy, rsa in drawn:
        p = rsa["primary_coords"]
        ax.plot(p[:, 1], p[:, 0], color="red", lw=1.6)
        ax.scatter([sx], [sy], c="lime", s=22, zorder=5)
        ax.scatter([rsa["tip_x"]], [rsa["tip_y"]], c="blue", s=22, zorder=5)
        ax.text(sx, sy - 12, str(pid), color="yellow", fontsize=8, ha="center")
    ax.set_title(f"{len(drawn)} plants: green = start, red = primary root, blue = tip")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig("outputs/pipeline_overlay.png", dpi=90)
    print("saved outputs/primary_roots.csv and outputs/pipeline_overlay.png")


if __name__ == "__main__":
    main()
