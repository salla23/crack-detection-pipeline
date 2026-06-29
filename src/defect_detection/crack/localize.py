"""
Per-instance crack geometry: skeletonize each 8-connected component,
measure length from skeleton pixel count, and width from the Euclidean
distance transform evaluated at skeleton pixels (width ≈ 2 × EDT).
"""
from __future__ import annotations

from typing import List

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import measure
from skimage.morphology import skeletonize

from ..base import DefectInstance


def _severity(mean_width_px: float) -> str:
    if mean_width_px < 3.0:
        return "hairline"
    elif mean_width_px < 8.0:
        return "moderate"
    return "severe"


def localize(
    mask: np.ndarray,
    min_skeleton_length: int = 10,
) -> List[DefectInstance]:
    """
    Return one DefectInstance per 8-connected crack region.

    Parameters
    ----------
    mask:
        Boolean or 0/255 uint8 crack mask.
    min_skeleton_length:
        Discard instances whose skeleton is shorter than this many pixels
        (removes noise blobs that survive the morphological clean-up).

    Returns
    -------
    List of DefectInstance, one per component, sorted by label.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []

    # Single EDT pass on the whole mask; re-used across all instances.
    edt = distance_transform_edt(mask)

    # 8-connectivity (connectivity=2) keeps diagonally-touching pixels in one
    # component, which is critical for the routing graph to stay connected.
    labeled = measure.label(mask, connectivity=2)

    instances: List[DefectInstance] = []
    for rp in measure.regionprops(labeled):
        inst_mask = labeled == rp.label
        skel = skeletonize(inst_mask)
        coords = np.argwhere(skel)
        skel_len = len(coords)
        if skel_len < min_skeleton_length:
            continue

        widths = 2.0 * edt[coords[:, 0], coords[:, 1]]
        mean_w = float(widths.mean())
        max_w = float(widths.max())

        instances.append(
            DefectInstance(
                label=rp.label,
                area_px=rp.area,
                bbox=rp.bbox,
                skeleton_length_px=float(skel_len),
                mean_width_px=mean_w,
                max_width_px=max_w,
                severity=_severity(mean_w),
                skeleton_coords=coords,
            )
        )

    return instances
