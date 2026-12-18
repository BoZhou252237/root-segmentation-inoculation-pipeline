"""Run split_roots + RSA extraction on a synthetic plate (no data or model needed).

    uv run python scripts/demo_synthetic.py
Writes assets/demo_rsa.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rootpipe.rsa import extract_rsa, plot_rsa
from rootpipe.plants import plant_labels
from rootpipe.split_roots import split_roots
from rootpipe.synthetic import make_demo, make_grid_demo


def demo_two_rows():
    """Plate with two rows of plants: find the plants, split the roots, locate every primary tip."""
    root, truth = make_grid_demo(rows=2, per_row=8)
    labels, starts = plant_labels(root)
    plants = split_roots(root, labels)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(root > 0, cmap="gray_r", alpha=0.4)
    errors = []
    for (x, y, row), (pid, mask) in zip(starts, plants.items()):
        rsa = extract_rsa(mask, seed_xy=(x, y), start_mode="seed")
        if rsa is None:
            continue
        ax.plot(rsa["primary_coords"][:, 1], rsa["primary_coords"][:, 0], color="tab:red", lw=1.5)
        ax.scatter([x], [y], c="lime", s=25, zorder=5)
        ax.scatter([rsa["tip_x"]], [rsa["tip_y"]], c="blue", s=25, zorder=5)
        t = min(truth, key=lambda t: abs(t["start"][0] - x) + abs(t["start"][1] - y))
        errors.append(float(np.hypot(rsa["tip_x"] - t["tip"][0], rsa["tip_y"] - t["tip"][1])))
    ax.set_title(f"{len(starts)} plants found in {1 + max(r for *_, r in starts)} rows "
                 f"(true: {len(truth)}); median tip error {np.median(errors):.1f} px")
    ax.axis("off")
    out = Path("assets/demo_two_rows.png")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    print(f"two-row demo: {len(starts)} plants (true {len(truth)}), median tip error {np.median(errors):.1f} px; saved {out}")


def main():
    root, labels, truth = make_demo()
    plants = split_roots(root, labels)
    fig, axes = plt.subplots(1, len(plants), figsize=(4 * len(plants), 6))
    for ax, (pid, mask) in zip(axes, plants.items()):
        ys, xs = (labels == pid).nonzero()
        rsa = extract_rsa(mask, seed_xy=(xs.mean(), ys.mean()))
        true_len, tip_x, tip_y = truth[pid]
        print(f"plant {pid}: length {rsa['primary_length_px']:.0f} px (true {true_len:.0f}), "
              f"tip ({rsa['tip_x']}, {rsa['tip_y']}) (true ({tip_x}, {tip_y}))")
        plot_rsa(mask, rsa, ax=ax, title=f"plant {pid}")
    out = Path("assets/demo_rsa.png")
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("saved", out)
    demo_two_rows()


if __name__ == "__main__":
    main()
