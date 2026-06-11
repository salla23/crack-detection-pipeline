"""
Pipeline orchestrator.

Wires segmentation → localization → visualization into a single callable,
and exposes per-image statistics as a plain dict.
"""

import time
import numpy as np
import cv2
from typing import Dict, Any, List

from .segmentation import segment_cracks
from .localization import localize_cracks, render_overlay, CrackInstance


def run_image(
    image_bgr: np.ndarray,
    seg_min_blob: int = 30,
    loc_min_skel: int = 10,
) -> Dict[str, Any]:
    """
    Run the full crack-detection pipeline on a single BGR image.

    Returns
    -------
    dict with keys:
      mask          - binary crack mask (H×W bool)
      instances     - list of CrackInstance
      overlay       - BGR visualization image
      stats         - dict of per-image numeric stats
      runtime_ms    - wall-clock time in milliseconds
    """
    t0 = time.perf_counter()

    mask = segment_cracks(
        image_bgr,
        min_blob_area=seg_min_blob,
    )

    instances: List[CrackInstance] = localize_cracks(mask, min_skeleton_length=loc_min_skel)
    overlay = render_overlay(image_bgr, mask, instances)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    crack_px = int(mask.sum())
    total_px = mask.size
    stats = {
        "crack_pixel_fraction": crack_px / total_px if total_px > 0 else 0.0,
        "num_instances": len(instances),
        "num_hairline": sum(1 for i in instances if i.severity == "hairline"),
        "num_moderate": sum(1 for i in instances if i.severity == "moderate"),
        "num_severe":   sum(1 for i in instances if i.severity == "severe"),
        "mean_width_px": float(np.mean([i.mean_width_px for i in instances])) if instances else 0.0,
        "total_skeleton_px": float(sum(i.skeleton_length_px for i in instances)),
    }

    return {
        "mask": mask,
        "instances": instances,
        "overlay": overlay,
        "stats": stats,
        "runtime_ms": elapsed_ms,
    }
