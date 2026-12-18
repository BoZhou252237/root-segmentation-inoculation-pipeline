"""Loading image/mask pairs (ChronoRoot 2.0 layout) and cutting training patches."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import flatten_illumination, load_gray

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_EXTS = (".nii.gz", ".nii", ".png", ".tif", ".tiff")

# Class ids as listed on the ChronoRoot2 dataset card (1 main root, 2 lateral roots, 3 seed,
# 4 hypocotyl, 5 leaves, 6 petiole). Verify them on your download with scripts/inspect_dataset.py.
ROOT_CLASSES = (1, 2)

_MASK_SUFFIX = re.compile(r"[_\-](mask|seg|segmentation|label|labels|gt)$", re.IGNORECASE)


def _stem(path: Path) -> str:
    name = path.name
    for ext in (".nii.gz", ".nii"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    else:
        name = path.stem
    return _MASK_SUFFIX.sub("", name).lower()


def discover_pairs(root) -> list[tuple[Path, Path]]:
    """Pair every image file under `root` with the mask file of the same name in the same folder.

    Pairing uses (folder, name stem), because file names such as 0.png repeat in many folders.
    Masks may carry a suffix such as _mask or _seg. Files without a partner are ignored.
    """
    root = Path(root)
    images, masks = {}, {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        key = (p.parent.relative_to(root).as_posix(), _stem(p))
        lower = p.name.lower()
        if lower.endswith((".nii.gz", ".nii")):
            masks[key] = p
        elif p.suffix.lower() in IMAGE_EXTS:
            images[key] = p
    return [(images[k], masks[k]) for k in sorted(images) if k in masks]


def load_mask(path) -> np.ndarray:
    """Read a label mask (NIfTI or an ordinary image file) as a 2-D integer array."""
    path = Path(path)
    if path.name.lower().endswith((".nii.gz", ".nii")):
        import nibabel as nib

        data = np.asarray(nib.load(str(path)).dataobj)
        data = np.squeeze(data)
    else:
        data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if data is None:
            raise IOError(f"Could not load mask: {path}")
        if data.ndim == 3:
            data = data[..., 0]
    if data.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {data.shape} for {path}")
    return data.astype(np.int16)


def align_mask(mask: np.ndarray, image_shape) -> np.ndarray:
    """Return the mask in the orientation of the image (NIfTI stores axes transposed).

    Only shape-based: it tries the mask as it is and transposed. Always check an overlay
    (scripts/inspect_dataset.py) because a flip cannot be detected from the shape.
    """
    if mask.shape == tuple(image_shape):
        return mask
    if mask.T.shape == tuple(image_shape):
        return mask.T
    raise ValueError(f"mask shape {mask.shape} does not match image shape {tuple(image_shape)}")


def binary_root_mask(mask: np.ndarray, classes=ROOT_CLASSES) -> np.ndarray:
    """1 where the label is one of `classes`, else 0."""
    return np.isin(mask, classes).astype(np.uint8)


def load_pair(image_path, mask_path, scale: float = 0.5, classes=ROOT_CLASSES, flatten: bool = True):
    """Load one image/mask pair: grey image (uint8) and binary root mask, both resized by `scale`."""
    gray = load_gray(image_path)
    mask = binary_root_mask(align_mask(load_mask(mask_path), gray.shape), classes)
    if scale != 1:
        size = (int(gray.shape[1] * scale), int(gray.shape[0] * scale))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    if flatten:
        gray = flatten_illumination(gray)
    return gray, mask


def patch_origins(height, width, size, stride):
    ys = list(range(0, max(height - size, 0) + 1, stride))
    xs = list(range(0, max(width - size, 0) + 1, stride))
    return [(y, x) for y in ys for x in xs]


class PatchDataset(Dataset):
    """Square patches cut from (image, mask) pairs.

    Patches with at least `min_fg` root pixels are always kept; a random `neg_keep` share of the
    other patches is kept too, so the network still sees plain background.
    """

    def __init__(self, pairs, size=256, stride=128, min_fg=0.001, neg_keep=0.1, augment=True, seed=0):
        self.pairs, self.size, self.augment = pairs, size, augment
        rng = np.random.default_rng(seed)
        self.index = []
        for i, (img, msk) in enumerate(pairs):
            if img.shape[0] < size or img.shape[1] < size:
                continue
            for y, x in patch_origins(*img.shape, size, stride):
                fg = msk[y : y + size, x : x + size].mean()
                if fg >= min_fg or rng.random() < neg_keep:
                    self.index.append((i, y, x))
        self._rng = np.random.default_rng(seed + 1)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, y, x = self.index[k]
        img, msk = self.pairs[i]
        a = img[y : y + self.size, x : x + self.size].astype(np.float32) / 255.0
        b = msk[y : y + self.size, x : x + self.size].astype(np.float32)
        if self.augment:
            if self._rng.random() < 0.5:
                a, b = a[:, ::-1], b[:, ::-1]
            if self._rng.random() < 0.5:
                a, b = a[::-1], b[::-1]
            turns = int(self._rng.integers(0, 4))
            a, b = np.rot90(a, turns), np.rot90(b, turns)
        return (torch.from_numpy(np.ascontiguousarray(a))[None],
                torch.from_numpy(np.ascontiguousarray(b))[None])
