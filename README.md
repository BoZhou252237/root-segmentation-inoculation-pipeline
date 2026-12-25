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
| Plant separation | `rootpipe.split_roots` | each root pixel goes to the plant that reaches it first through the mask (watershed with sideways steps penalised); fragments cut off by a gap go to the plant with the nearest root |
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

# 4. Train on the public data (the reported results used 60 epochs at full resolution; a GPU is
#    strongly recommended) and run the full pipeline on an image. --scale must be the same in
#    training and in run_pipeline.py.
uv run python scripts/train_model.py --data data/chronoroot --scale 1.0 --epochs 60 --batch-size 16
uv run python scripts/run_pipeline.py --checkpoint models/rootnet.pt --scale 1.0 --image path/to/plate.png
```

`run_pipeline.py` writes `outputs/primary_roots.csv` and `outputs/pipeline_overlay.png`. The CSV has one
row per plant: `plant`, `row`, `start_x`, `start_y`, `primary_length_px`, `tip_x`, `tip_y` (pixels of the
input image) and `tip_may_be_cut` (see Results). Add `--debug-split` to also write a picture showing
which plant every root pixel was given to.

A quick training smoke run without any data: `uv run python scripts/train_model.py --synthetic --epochs 3`.

## Data

- **ChronoRoot 2.0** (Gaggion et al.): infrared images of *A. thaliana* seedlings with expert
  multi-class segmentation masks. <https://huggingface.co/datasets/ngaggion/ChronoRoot2>
- Licence: **CC0 1.0**. Paper: arXiv:2504.14736.
- The images are not committed (size). `scripts/download_data.py` fetches the Arabidopsis subset.
- **Synthetic data:** `rootpipe.synthetic` generates plates and masks with known root length and tip position.

## Results

**Segmentation model (RootNet).** Trained from scratch on 939 ChronoRoot 2.0 image/mask pairs
(main and lateral roots merged into one root class) for 60 epochs. Validation plates are whole
plate folders held out from training, so no plate appears in both sets.

| Metric | Held-out plates |
| --- | --- |
| Dice | 0.78 |
| IoU | 0.64 |

The same validation set was used to pick the best epoch, so these numbers are slightly
optimistic. There is no separate test set.

**Full pipeline on a ChronoRoot plate.** Green = plant start, red = primary root, blue = tip,
orange = tip that may be cut by a neighbouring plant. The plate has two rows of seedlings and the
pipeline found 31 plants. The CSV has the same information in the column `tip_may_be_cut`.

![Pipeline output on a ChronoRoot 2.0 plate](assets/pipeline_demo_chronoroot.png)

**Known limitations**
- Roots from the top row that grow into the bottom row's seedlings are cut where they meet them
  (10 of 16 top-row plants on the demo plate), because the part below is given to the bottom-row
  plant. For those plants the reported tip is a lower bound, not the true tip. These tips are
  flagged with `tip_may_be_cut`.
- On other plants the primary root can stop early where the predicted mask has a gap (plants 15
  and 16 on the demo plate).
- Where neighbouring roots touch, the split between plants can give part of one root to another.
- Plant detection is weak on old plates with a few large plants and dense lateral roots.
- Plant splitting and tip positions are only checked by eye. ChronoRoot has no per-plant ground
  truth, so there are no tip-error numbers.

## What is not in this repository

- The original client images, labels, metadata and sample identifiers.
- Any screenshot or output derived from the client data.
- Any model weights trained on the client data. Weights are git-ignored; train your own with the commands above.
- Course-provided code and teaching material. All code here was written for this repository.

## Licence

MIT, see `LICENSE`. The dependencies keep their own licences (PyTorch, scikit-image, skan and others are permissive).
None of the direct dependencies is GPL or AGPL licensed. The ChronoRoot *dataset* is CC0; the ChronoRoot *software* is GPL-3.0 and is not used here.
