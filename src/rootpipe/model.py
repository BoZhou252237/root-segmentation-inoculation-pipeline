"""RootNet: a residual encoder-decoder for thin-structure (root) segmentation.

Input : (N, 1, H, W) grey-scale patches with values in [0, 1]; H and W divisible by 2**depth.
Output: (N, 1, H, W) one logit per pixel.

Design choices for roots that are only a few pixels wide and cover well under 1 % of the pixels:
- Every patch is standardised inside the model (zero mean, unit variance), so training and
  inference only need to scale pixel values to [0, 1] and the network ignores brightness and
  contrast differences between plates.
- Residual blocks with GroupNorm (works with the small batches that large patches force).
- Bilinear up-sampling followed by a 1x1 convolution in the decoder instead of transposed
  convolutions, which avoids checkerboard artefacts along thin lines.
- No stride in the first block, so 1-3 px wide roots stay visible at full resolution.
- Light spatial dropout in the bottleneck.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """3x3 conv - GroupNorm - ReLU - 3x3 conv - GroupNorm, plus a (1x1) shortcut."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)), inplace=True)
        y = self.norm2(self.conv2(y))
        return F.relu(y + self.shortcut(x), inplace=True)


class UpStep(nn.Module):
    """Bilinear x2 up-sampling, 1x1 channel reduction, concatenation with the skip, ResBlock."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, skip_ch, 1)
        self.block = ResBlock(2 * skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([self.reduce(x), skip], dim=1))


class RootNet(nn.Module):
    def __init__(self, in_channels: int = 1, base: int = 16, depth: int = 4, dropout: float = 0.1,
                 standardise: bool = True):
        super().__init__()
        self.depth = depth
        self.standardise = standardise
        ch = [base * 2**i for i in range(depth + 1)]
        self.stem = ResBlock(in_channels, ch[0])
        self.downs = nn.ModuleList([ResBlock(ch[i], ch[i + 1]) for i in range(depth)])
        self.drop = nn.Dropout2d(dropout)
        self.ups = nn.ModuleList([UpStep(ch[i + 1], ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        if x.shape[-1] % 2**self.depth or x.shape[-2] % 2**self.depth:
            raise ValueError(f"height and width must be divisible by {2 ** self.depth}, got {tuple(x.shape[-2:])}")
        if self.standardise:
            x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-3)
        skips = [self.stem(x)]
        for down in self.downs:
            skips.append(down(F.max_pool2d(skips[-1], 2)))
        x = self.drop(skips[-1])
        for up, skip in zip(self.ups, reversed(skips[:-1])):
            x = up(x, skip)
        return self.head(x)


def build_model(**config) -> RootNet:
    """Build a RootNet from a config dict (the same dict is stored in checkpoints as model_config)."""
    return RootNet(**config)
