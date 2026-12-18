"""Whole-image inference by overlapping tiles."""

from __future__ import annotations

import math

import numpy as np
import torch

from .model import build_model
from .train import default_device


def load_checkpoint(path, device: str | None = None):
    """Rebuild the model from the config stored in the checkpoint and load its weights."""
    device = device or default_device()
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model.eval()


@torch.no_grad()
def predict_probability(model, gray: np.ndarray, patch: int = 256, overlap: int = 64, batch: int = 8):
    """Root probability map (float32, same size as `gray`), averaged over overlapping tiles."""
    device = next(model.parameters()).device
    x = gray.astype(np.float32) / 255.0
    h, w = x.shape
    stride = patch - overlap

    def padded(n):
        return patch if n <= patch else patch + math.ceil((n - patch) / stride) * stride

    H, W = padded(h), padded(w)
    xp = np.pad(x, ((0, H - h), (0, W - w)), mode="edge")
    acc = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    origins = [(y, x0) for y in range(0, H - patch + 1, stride) for x0 in range(0, W - patch + 1, stride)]
    for i in range(0, len(origins), batch):
        chunk = origins[i : i + batch]
        tiles = np.stack([xp[y : y + patch, x0 : x0 + patch] for y, x0 in chunk])[:, None]
        prob = torch.sigmoid(model(torch.from_numpy(tiles).to(device))).cpu().numpy()[:, 0]
        for (y, x0), p in zip(chunk, prob):
            acc[y : y + patch, x0 : x0 + patch] += p
            cnt[y : y + patch, x0 : x0 + patch] += 1
    return (acc / np.maximum(cnt, 1))[:h, :w]
