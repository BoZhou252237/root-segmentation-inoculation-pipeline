"""Train RootNet.

    uv run python scripts/train_model.py --synthetic --epochs 3          # quick smoke run, no data
    uv run python scripts/train_model.py --data data/chronoroot --epochs 30
Checkpoints go to models/ (git-ignored).
"""

import argparse
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # let unsupported ops fall back to CPU on Apple GPUs

from rootpipe.data import discover_pairs, load_pair
from rootpipe.synthetic import synthetic_plate
from rootpipe.train import TrainConfig, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/chronoroot")
    ap.add_argument("--synthetic", action="store_true", help="train on generated plates instead")
    ap.add_argument("--scale", type=float, default=0.5, help="resize factor for real images")
    ap.add_argument("--max-images", type=int, default=None, help="use at most this many pairs, spread evenly")
    ap.add_argument("--min-root-px", type=int, default=200, help="skip images with fewer root pixels (after scaling)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=0, help="data-loading processes (try 4-8 on a server)")
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    ap.add_argument("--out", default="models/rootnet.pt")
    args = ap.parse_args()

    groups = None
    if args.synthetic:
        pairs = [synthetic_plate(size=512, n_plants=4, seed=s) for s in range(12)]
    else:
        found = discover_pairs(args.data)
        if not found:
            raise SystemExit(f"no image/mask pairs under {args.data}; run scripts/download_data.py first")
        if args.max_images and len(found) > args.max_images:  # evenly spread, not just the first folder
            step = len(found) / args.max_images
            found = [found[int(i * step)] for i in range(args.max_images)]
        pairs, groups, skipped = [], [], 0
        for img_path, mask_path in found:
            try:
                gray, mask = load_pair(img_path, mask_path, scale=args.scale)
            except ValueError as e:  # e.g. mask and image shapes do not match
                print(f"skipping {img_path.name}: {e}")
                skipped += 1
                continue
            if int(mask.sum()) < args.min_root_px:  # e.g. germination images with seeds but no roots yet
                skipped += 1
                continue
            pairs.append((gray, mask))
            groups.append(str(img_path.parent))  # all frames of one plate/video stay on one side of the split
        print(f"loaded {len(pairs)} pairs from {len(set(groups))} plates; skipped {skipped} (no roots or bad shape)")
        if not pairs:
            raise SystemExit("no usable pairs; lower --min-root-px or check the data")
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, patch=args.patch, stride=args.patch // 2,
                      num_workers=args.workers)
    train(pairs, cfg, out=args.out, device=args.device, groups=groups)
    print("saved", args.out)


if __name__ == "__main__":
    main()
