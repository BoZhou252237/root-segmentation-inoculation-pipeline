"""Full pipeline on one image: segment roots -> find plants -> split roots per plant -> primary root and tip.

    uv run python scripts/run_pipeline.py --checkpoint models/rootnet.pt --image path/to/plate.png --scale 1.0

Writes outputs/primary_roots.csv (coordinates in pixels of the input image) and
outputs/pipeline_overlay.png (green = plant start, red = primary root, blue = tip, orange = tip that may be cut).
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
from rootpipe.plants import flag_cut_tips, plant_labels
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
    ap.add_argument("--debug-split", action="store_true",
                    help="also write outputs/split_debug.png: every root pixel coloured by the plant it was given to")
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
    plants = split_roots(root, labels)
    snap = 0.06 * root.shape[0]  # how far the detected plant start may sit from the start of its path
    for (sx, sy, row), (pid, mask) in zip(starts, plants.items()):
        rsa = extract_rsa(mask, seed_xy=(sx, sy), start_mode="seed", max_trim=0)
        if rsa is None or rsa["primary_length_px"] < min_len_px:
            dropped += 1
            continue
        # The path can begin above the detected start (plant 1: the start was found too low on the
        # root) or below it (plant 30: the path starts at the nearest junction). Above: use the
        # path start. Below and close by: use the detected start and add the missing stretch.
        px, py, length = rsa["start_x"], rsa["start_y"], rsa["primary_length_px"]
        gap = float(np.hypot(sx - px, sy - py))
        if sy <= py and gap <= snap:
            px, py, length = sx, sy, length + gap
        drawn.append((pid, px, py, rsa))
        rows.append({"plant": pid, "row": row, "start_x": px / args.scale, "start_y": py / args.scale,
                     "primary_length_px": length / args.scale,
                     "tip_x": rsa["tip_x"] / args.scale, "tip_y": rsa["tip_y"] / args.scale})
    cut_dist = 0.05 * root.shape[0]  # a tip this close to another plant's start is probably cut there
    if drawn:
        cut = flag_cut_tips([(r["tip_x"], r["tip_y"]) for r in rows], [(r["start_x"], r["start_y"]) for r in rows],
                            cut_dist / args.scale)
        for r, c in zip(rows, cut):
            r["tip_may_be_cut"] = bool(c)
    else:
        cut = np.zeros(0, bool)
    df = pd.DataFrame(rows)
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/primary_roots.csv", index=False)
    print(df.to_string(index=False) if len(df) else "no plants found")
    print(f"\n{int(cut.sum())} tips may be cut (end next to another plant's start): see tip_may_be_cut")
    print(f"{len(df)} plants kept, {dropped} dropped (primary root shorter than {args.min_length:.0%} of image height)")

    fig, ax = plt.subplots(figsize=(16, 12))
    ax.imshow(small, cmap="gray")
    ax.imshow(np.ma.masked_equal(root, 0), cmap="cool", alpha=0.35, vmin=0, vmax=255)
    for (pid, sx, sy, rsa), is_cut in zip(drawn, cut):
        p = rsa["primary_coords"]
        ax.plot(p[:, 1], p[:, 0], color="red", lw=1.6)
        ax.scatter([sx], [sy], c="lime", s=22, zorder=5)
        ax.scatter([rsa["tip_x"]], [rsa["tip_y"]], c="orange" if is_cut else "blue", s=22, zorder=5)
        ax.text(sx, sy - 12, str(pid), color="yellow", fontsize=8, ha="center")
    ax.set_title(f"{len(drawn)} plants: green = start, red = primary root, blue = tip, "
                 "orange = tip that may be cut by a neighbouring plant")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig("outputs/pipeline_overlay.png", dpi=90)
    plt.close(fig)

    if args.debug_split:
        canvas = np.stack([small] * 3, axis=-1).astype(np.float32) * 0.6
        cmap = plt.get_cmap("tab20")
        for pid, m in plants.items():
            canvas[m > 0] = np.array(cmap((pid - 1) % 20)[:3]) * 255
        fig, ax = plt.subplots(figsize=(16, 12))
        ax.imshow(canvas.astype(np.uint8))
        for (sx, sy, _), pid in zip(starts, plants):
            ax.text(sx, sy - 12, str(pid), color="yellow", fontsize=8, ha="center")
        ax.set_title("which plant each root pixel was given to (same colour = same plant)")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig("outputs/split_debug.png", dpi=90)
        plt.close(fig)
        print("saved outputs/split_debug.png")
    print("saved outputs/primary_roots.csv and outputs/pipeline_overlay.png")


if __name__ == "__main__":
    main()
