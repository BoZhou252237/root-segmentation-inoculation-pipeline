"""Image preprocessing: grey-scale conversion and illumination flattening."""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """8-bit single-channel version of a grey, BGR or BGRA image (alpha is dropped)."""
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        image = cv2.cvtColor(image, code)
    return image


def load_gray(path) -> np.ndarray:
    """Read an image file as 8-bit grey-scale."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise IOError(f"Could not load image: {path}")
    return to_gray(image)


def flatten_illumination(gray: np.ndarray, level: float = 170.0, blur_sigma: float = 12.0,
                         scale: int = 8, ignore_below: int = 25) -> np.ndarray:
    """Divide out uneven illumination so the background gets the same grey level everywhere.

    The illumination is estimated on a 1/scale copy with a heavy Gaussian blur that ignores very
    dark pixels (image borders). The correction is multiplicative, so the contrast of a root
    relative to its local background is preserved.
    """
    height, width = gray.shape
    gray_f = gray.astype(np.float32)
    valid = (gray > ignore_below).astype(np.float32)

    def small(a):
        return cv2.resize(a, (max(1, width // scale), max(1, height // scale)), interpolation=cv2.INTER_AREA)

    numerator = cv2.GaussianBlur(small(gray_f * valid), (0, 0), blur_sigma)
    denominator = cv2.GaussianBlur(small(valid), (0, 0), blur_sigma)
    background = cv2.resize(numerator / np.maximum(denominator, 1e-3), (width, height),
                            interpolation=cv2.INTER_LINEAR)
    return np.clip(gray_f / np.maximum(background, 1.0) * level, 0, 255).astype(np.uint8)


def pad_to_multiple(array: np.ndarray, multiple: int, value=0):
    """Pad bottom/right so both sides are a multiple of `multiple`. Returns (padded, (h, w) original)."""
    h, w = array.shape[:2]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph == 0 and pw == 0:
        return array, (h, w)
    return np.pad(array, ((0, ph), (0, pw)), mode="constant", constant_values=value), (h, w)
