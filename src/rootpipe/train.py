"""Training loop: BCE + soft Dice on root patches, with a held-out validation split of whole images."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import PatchDataset
from .model import build_model


def default_device() -> str:
    """CUDA if available, then Apple-silicon GPU (mps), else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 8
    lr: float = 1e-3
    patch: int = 256
    stride: int = 128
    val_fraction: float = 0.2
    seed: int = 42
    num_workers: int = 0
    model: dict = field(default_factory=lambda: {"base": 16, "depth": 4, "dropout": 0.1})


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def combined_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def evaluate(model, loader, device):
    """Pixel Dice and IoU over all validation patches at threshold 0.5."""
    model.eval()
    inter = pred_sum = true_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = (torch.sigmoid(model(x)) > 0.5).float()
        inter += (pred * y).sum().item()
        pred_sum += pred.sum().item()
        true_sum += y.sum().item()
    dice = 2 * inter / max(pred_sum + true_sum, 1)
    iou = inter / max(pred_sum + true_sum - inter, 1)
    return {"dice": dice, "iou": iou}


def split_images(n, val_fraction, seed, groups=None):
    """Split into (train_idx, val_idx) by whole image, or by whole group when `groups` is given.

    Groups are for images that belong together (frames of the same plate or video). Putting
    near-identical frames on both sides would make the validation score look better than it is.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        order = rng.permutation(n)
        n_val = max(1, int(round(n * val_fraction))) if n > 1 else 0
        return order[n_val:].tolist(), order[:n_val].tolist()
    if len(groups) != n:
        raise ValueError("groups must have one entry per image")
    names = sorted(set(groups))
    rng.shuffle(names)
    target = max(1, int(round(n * val_fraction))) if len(names) > 1 else 0
    val_groups, count = set(), 0
    for g in names:
        if count >= target or len(val_groups) == len(names) - 1:
            break
        val_groups.add(g)
        count += sum(1 for x in groups if x == g)
    val = [i for i, g in enumerate(groups) if g in val_groups]
    return [i for i in range(n) if i not in set(val)], val


def train(pairs, cfg: TrainConfig, out: str | Path | None = None, device: str | None = None, groups=None):
    """Train RootNet on a list of (grey uint8 image, binary mask) pairs.

    `groups` (one label per pair, e.g. the plate folder) keeps all frames of a plate on one side of the split.
    Saves the best checkpoint (by validation Dice) to `out` as {"model_state", "model_config"}.
    Returns the per-epoch history.
    """
    torch.manual_seed(cfg.seed)
    device = device or default_device()
    tr_idx, va_idx = split_images(len(pairs), cfg.val_fraction, cfg.seed, groups)
    train_ds = PatchDataset([pairs[i] for i in tr_idx], cfg.patch, cfg.stride, augment=True, seed=cfg.seed)
    val_ds = PatchDataset([pairs[i] for i in va_idx], cfg.patch, cfg.patch, min_fg=0.0, neg_keep=0.2,
                          augment=False, seed=cfg.seed)
    if len(train_ds) == 0:
        raise ValueError("no training patches: check patch size and image sizes")
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers)

    model = build_model(**cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_amp = device == "cuda"  # mixed precision: faster on NVIDIA GPUs
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best = [], -1.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = combined_loss(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x)
            count += len(x)
        sched.step()
        metrics = evaluate(model, val_dl, device) if len(val_ds) else {"dice": float("nan"), "iou": float("nan")}
        row = {"epoch": epoch, "train_loss": total / max(count, 1), **metrics, "seconds": time.time() - t0}
        history.append(row)
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val dice {metrics['dice']:.4f}  iou {metrics['iou']:.4f}")
        score = metrics["dice"] if len(val_ds) else -row["train_loss"]
        if out is not None and score > best:
            best = score
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "model_config": cfg.model}, out)
    if out is not None:
        Path(out).with_suffix(".json").write_text(json.dumps({"config": asdict(cfg), "history": history}, indent=2))
    return history
