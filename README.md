# Root segmentation and inoculation pipeline

A computer vision pipeline that segments *Arabidopsis thaliana* roots in Petri-dish images, separates
the roots of each plant, and finds the **primary root length and root-tip position** of every plant.
The tip coordinates are what a liquid-handling robot needs to inoculate a root tip at the right spot.

> **Data notice.** The original client data (images, labels, metadata, sample identifiers) and every
> model trained on it are **intentionally not included** in this repository. All results here come
> from a public dataset (ChronoRoot 2.0, CC0) and from synthetic data, with a model trained from
> scratch on that public data.

## The problem

Plant phenotyping labs grow seedlings on agar plates and photograph them every day. To treat roots
automatically (for example, to place a drop of microbes on a root tip), a robot needs to know where
each plant's primary root ends, in image coordinates. That takes four steps:

1. segment the roots from the background (thin structures, well under 1 % of the pixels),
2. decide which roots belong to which plant (roots touch and cross),
3. find the primary root of each plant among its many lateral roots,
4. report its length and tip position.

## Approach

| Step | Module | Idea |
|---|---|---|
| Preprocessing | `rootpipe.preprocessing` | grey-scale conversion and multiplicative illumination flattening, so the background has the same level everywhere |
| Segmentation | `rootpipe.model`, `rootpipe.train` | `RootNet`, a residual encoder-decoder with per-patch standardisation, GroupNorm and bilinear up-sampling; trained on patches with BCE + Dice loss; validated on whole held-out images |
| Plant detection | `rootpipe.plants` | plant starts = free upper ends of the root skeleton where the root runs downward; grouped into rows by height and merged by spacing, so plates with one or several rows work (seed masks can be used instead) |
| Plant separation | `rootpipe.split_roots` | each root pixel goes to the plant that reaches it first through the mask (watershed with sideways steps penalised) |
| Root architecture | `rootpipe.rsa` | skeleton, short-spur pruning, gap bridging, graph of branches; the primary root is the deepest path with the fewest sharp turns at forks |

The RSA and plant-splitting steps are tested on synthetic plates with known ground truth (`tests/`).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer.

```bash
git clone https://github.com/BoZhou252237/root-segmentation-inoculation-pipeline.git
cd root-segmentation-inoculation-pipeline
uv sync
```

## Run

```bash
# 1. Demo on synthetic data: no download, no model needed (writes assets/demo_rsa.png and assets/demo_two_rows.png)
uv run python scripts/demo_synthetic.py

# 2. Tests
uv run pytest

# 3. Real images: download the public Arabidopsis subset (large), then inspect it
uv run python scripts/download_data.py
uv run python scripts/inspect_dataset.py --data data/chronoroot

# 4. Train on the public data and run the full pipeline on an image
uv run python scripts/train_model.py --data data/chronoroot --epochs 30
uv run python scripts/run_pipeline.py --checkpoint models/rootnet.pt --image path/to/plate.png
```

A quick training smoke run without any data: `uv run python scripts/train_model.py --synthetic --epochs 3`.

## Data

- **ChronoRoot 2.0** (Gaggion et al.): infrared images of *A. thaliana* seedlings with expert
  multi-class segmentation masks. <https://huggingface.co/datasets/ngaggion/ChronoRoot2>
- Licence: **CC0 1.0**. Paper: arXiv:2504.14736.
- The images are not committed (size). `scripts/download_data.py` fetches the Arabidopsis subset.
- **Synthetic data:** `rootpipe.synthetic` generates plates and masks with known root length and tip position.

## Results

_To fill in after training on ChronoRoot: validation Dice/IoU, example overlays, tip-position accuracy
on held-out images._

## What is not in this repository

- The original client images, labels, metadata and sample identifiers.
- Any screenshot or output derived from the client data.
- Any model weights trained on the client data. Weights are git-ignored; train your own with the commands above.
- Course-provided code and teaching material. All code here was written for this repository.

## Licence

MIT, see `LICENSE`. The dependencies keep their own licences (PyTorch, scikit-image, skan and others are permissive).
No AGPL/GPL-licensed library is used. The ChronoRoot *dataset* is CC0; the ChronoRoot *software* is GPL-3.0 and is not used here.
