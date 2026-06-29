"""
CLAHE local-contrast enhancement followed by Difference-of-Gaussians band-pass.

Stage order
-----------
  gray (uint8) → CLAHE (uint8) → DoG response (float64 [0, 1])

The DoG band-pass highlights dark crack features at the sigma_low–sigma_high
width range: DoG = G(sigma_high) − G(sigma_low) is positive where the image
is darker than its local neighbourhood (dark cracks on a bright pavement
background).
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 3.0,
    grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Apply CLAHE to a uint8 grayscale image.

    clip_limit: contrast-limiting threshold per tile (higher → more contrast).
    grid_size: (cols, rows) of non-overlapping tiles.
    Returns uint8 enhanced image.
    """
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(grid_size[0]), int(grid_size[1])),
    )
    return clahe.apply(gray)


def apply_dog(
    enhanced: np.ndarray,
    sigma_low: float = 1.0,
    sigma_high: float = 3.0,
) -> np.ndarray:
    """
    Difference-of-Gaussians band-pass filter.

    DoG = G(sigma_high) − G(sigma_low)

    Positive response: pixels darker than their neighbourhood at the chosen
    scale band (crack-width range ≈ [2*sigma_low, 2*sigma_high] px).
    Negative response (bright ridges) is clipped to zero.

    Returns float64 in [0, 1].
    """
    f = enhanced.astype(np.float64) / 255.0
    g_lo = gaussian_filter(f, sigma=float(sigma_low))
    g_hi = gaussian_filter(f, sigma=float(sigma_high))
    dog = g_hi - g_lo          # positive where image is darker than surroundings
    dog = np.clip(dog, 0.0, None)
    top = dog.max()
    if top > 0.0:
        dog /= top
    return dog


def preprocess(
    gray: np.ndarray,
    clip_limit: float = 3.0,
    grid_size: Tuple[int, int] = (8, 8),
    sigma_low: float = 1.0,
    sigma_high: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run CLAHE then DoG on a uint8 grayscale image.

    Returns (clahe_img uint8, dog_response float64 [0,1]).
    """
    clahe_img = apply_clahe(gray, clip_limit=clip_limit, grid_size=grid_size)
    dog = apply_dog(clahe_img, sigma_low=sigma_low, sigma_high=sigma_high)
    return clahe_img, dog
