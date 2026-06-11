"""
Crack localization and measurement module.

Given a binary crack mask, this module extracts per-crack geometric
properties using:
  - Connected-component labelling for instance segmentation
  - Skeletonisation for crack centreline extraction
  - Euclidean Distance Transform (EDT) for width estimation:
      width ≈ 2 × EDT at each skeleton pixel

This approach gives per-segment {length, mean_width, max_width, severity}
without any additional learning.
"""

import numpy as np
from skimage import measure
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class CrackInstance:
    """Geometric properties of a single connected crack instance."""
    label: int
    area_px: int
    bbox: Tuple[int, int, int, int]      # (row_min, col_min, row_max, col_max)
    skeleton_length_px: float
    mean_width_px: float
    max_width_px: float
    severity: str                         # "hairline" | "moderate" | "severe"
    skeleton_coords: np.ndarray = field(repr=False)  # (N, 2) array


def _severity_label(mean_width: float) -> str:
    """Classify crack severity by estimated mean width (pixels)."""
    if mean_width < 3.0:
        return "hairline"
    elif mean_width < 8.0:
        return "moderate"
    return "severe"


def localize_cracks(
    mask: np.ndarray,
    min_skeleton_length: int = 10,
) -> List[CrackInstance]:
    """
    Extract geometric properties for each crack instance in a binary mask.

    Parameters
    ----------
    mask : np.ndarray of bool
        Binary crack mask (True = crack pixel).
    min_skeleton_length : int
        Instances whose skeleton is shorter than this (pixels) are discarded
        as likely noise.

    Returns
    -------
    List of CrackInstance, one per detected crack.
    """
    mask = mask.astype(bool)
    if not mask.any():
        return []

    # EDT on the full mask: each pixel's value = distance to background
    edt = distance_transform_edt(mask)

    # Label connected components
    labeled = measure.label(mask, connectivity=2)
    rprops = measure.regionprops(labeled)

    instances: List[CrackInstance] = []
    for rp in rprops:
        instance_mask = labeled == rp.label
        skel = skeletonize(instance_mask)
        skel_coords = np.argwhere(skel)
        skel_len = len(skel_coords)

        if skel_len < min_skeleton_length:
            continue

        # width = 2 × EDT at skeleton pixels
        widths = 2.0 * edt[skel_coords[:, 0], skel_coords[:, 1]]
        mean_w = float(widths.mean())
        max_w = float(widths.max())

        instances.append(CrackInstance(
            label=rp.label,
            area_px=rp.area,
            bbox=rp.bbox,
            skeleton_length_px=float(skel_len),
            mean_width_px=mean_w,
            max_width_px=max_w,
            severity=_severity_label(mean_w),
            skeleton_coords=skel_coords,
        ))

    return instances


def render_overlay(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    instances: List[CrackInstance],
) -> np.ndarray:
    """
    Return a BGR visualization with mask overlay and skeleton/width coloring.

    Colour coding:
      - hairline  → green
      - moderate  → yellow
      - severe    → red
    """
    overlay = image_bgr.copy().astype(np.float32)

    # Semi-transparent mask tint (blue channel)
    tint = np.zeros_like(overlay)
    tint[mask, 0] = 200  # blue channel
    overlay = np.clip(overlay * 0.7 + tint * 0.3, 0, 255).astype(np.uint8)

    color_map = {
        "hairline": (0, 200, 0),    # green
        "moderate": (0, 200, 220),  # yellow (BGR)
        "severe":   (0, 0, 230),    # red (BGR)
    }

    for inst in instances:
        color = color_map[inst.severity]
        for r, c in inst.skeleton_coords:
            # Draw a circle proportional to estimated width
            radius = max(1, int(inst.mean_width_px / 2))
            import cv2
            cv2.circle(overlay, (c, r), radius, color, -1)

    return overlay
