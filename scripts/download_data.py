"""Download part of the public ChronoRoot 2.0 Arabidopsis subset (CC0-1.0) from Hugging Face.

Usage:
    uv run python scripts/download_data.py --list                  # list what exists
    uv run python scripts/download_data.py --max-pairs 150         # 150 image/mask pairs, spread evenly
    uv run python scripts/download_data.py --subdir Etiolation     # only one folder
    uv run python scripts/download_data.py                         # everything (several GB)

Files that are already on disk are skipped, so an interrupted download can simply be re-run.

Data: https://huggingface.co/datasets/ngaggion/ChronoRoot2
Paper: Gaggion et al., "ChronoRoot 2.0", arXiv:2504.14736
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "ngaggion/ChronoRoot2"
SUBSET = "ArabidopsisDataset"  # the tomato/medicago folders are not needed
DEST = Path("data/chronoroot")


def pair_files(files: list[str]) -> list[tuple[str, str]]:
    """Group files into (image, mask) pairs by path without extension."""
    images, masks = {}, {}
    for f in files:
        if f.endswith(".nii.gz"):
            masks[f[: -len(".nii.gz")]] = f
        elif f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            images[f.rsplit(".", 1)[0]] = f
    return [(images[k], masks[k]) for k in sorted(images) if k in masks]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list files, do not download")
    parser.add_argument("--subdir", default="", help="only files under ArabidopsisDataset/<subdir>")
    parser.add_argument("--max-pairs", type=int, default=None, help="download at most this many image/mask pairs")
    args = parser.parse_args()

    prefix = f"{SUBSET}/{args.subdir}".rstrip("/") + "/"
    files = [f for f in HfApi().list_repo_files(REPO_ID, repo_type="dataset") if f.startswith(prefix)]
    pairs = pair_files(files)
    print(f"{len(files)} files, {len(pairs)} image/mask pairs under {prefix}")

    if args.max_pairs and len(pairs) > args.max_pairs:
        step = len(pairs) / args.max_pairs  # evenly spread, so not only one video
        pairs = [pairs[int(i * step)] for i in range(args.max_pairs)]
        print(f"keeping {len(pairs)} pairs, spread over the dataset")

    if args.list:
        for image, mask in pairs[:20]:
            print(" ", image, "+", Path(mask).name)
        return

    DEST.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(DEST).free / 1e9
    print(f"free disk space: {free_gb:.1f} GB (images are large: expect roughly 3-4 MB per pair or more)")

    for n, (image, mask) in enumerate(pairs, start=1):
        for f in (image, mask):
            hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir=DEST)
        if n % 25 == 0 or n == len(pairs):
            print(f"  {n}/{len(pairs)} pairs")
    print(f"Done. Data is in {DEST}")


if __name__ == "__main__":
    main()
