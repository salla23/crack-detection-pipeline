"""
Concrete crack-detection pipeline: CLAHE → DoG → Otsu mask → 8-CC instances
→ Chinese-Postman route.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from skimage import measure
from skimage.morphology import binary_closing, disk

from ..base import DefectInstance, DefectPipeline, Route
from .localize import localize
from .preprocess import preprocess
from .routing import plan_route, route_distance_px


class CrackPipeline(DefectPipeline):
    """
    Full crack-detection pipeline for road-surface images.

    Preprocessing
    ~~~~~~~~~~~~~
    CLAHE (clip_limit, grid_size) → DoG band-pass (sigma_low, sigma_high)

    Masking
    ~~~~~~~
    Otsu threshold on DoG response → morphological close (disk radius
    close_radius) → small-blob removal (area < min_blob_area).

    Instances
    ~~~~~~~~~
    8-connected components → skeletonize → EDT width → severity label.

    Routing
    ~~~~~~~
    Chinese Postman over the union skeleton of all instances.

    Parameters
    ----------
    clip_limit       : CLAHE contrast-clip limit (default 3.0).
    grid_size        : CLAHE tile grid (default (8, 8)).
    sigma_low        : DoG narrow-Gaussian sigma in pixels (default 1.0).
    sigma_high       : DoG wide-Gaussian sigma in pixels (default 3.0).
    min_blob_area    : Smallest foreground blob kept after Otsu (default 150 px).
    close_radius     : Morphological-closing disk radius (default 2 px).
    min_skeleton_length : Minimum skeleton pixels per kept instance (default 10).
    """

    def __init__(
        self,
        clip_limit: float = 3.0,
        grid_size: Tuple[int, int] = (8, 8),
        sigma_low: float = 1.0,
        sigma_high: float = 3.0,
        min_blob_area: int = 150,
        close_radius: int = 2,
        min_skeleton_length: int = 10,
    ) -> None:
        self.clip_limit = clip_limit
        self.grid_size = grid_size
        self.sigma_low = sigma_low
        self.sigma_high = sigma_high
        self.min_blob_area = min_blob_area
        self.close_radius = close_radius
        self.min_skeleton_length = min_skeleton_length

    # ------------------------------------------------------------------ #
    # DefectPipeline abstract methods
    # ------------------------------------------------------------------ #

    def preprocess(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (clahe_img uint8, dog_response float64 [0,1])."""
        return preprocess(
            gray,
            clip_limit=self.clip_limit,
            grid_size=self.grid_size,
            sigma_low=self.sigma_low,
            sigma_high=self.sigma_high,
        )

    def mask(self, dog_response: np.ndarray) -> np.ndarray:
        """
        Otsu threshold on DoG → morphological close → small-blob removal.

        Returns a boolean mask (True = crack pixel).
        """
        dog_u8 = (dog_response * 255.0).astype(np.uint8)
        _, binary = cv2.threshold(
            dog_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        binary = binary.astype(bool)

        if self.close_radius > 0:
            binary = binary_closing(binary, disk(self.close_radius))

        labeled = measure.label(binary, connectivity=2)
        for rp in measure.regionprops(labeled):
            if rp.area < self.min_blob_area:
                binary[rp.coords[:, 0], rp.coords[:, 1]] = False

        return binary

    def instances(self, mask: np.ndarray) -> List[DefectInstance]:
        """8-connected components → skeletonize → EDT width → severity."""
        return localize(mask, min_skeleton_length=self.min_skeleton_length)

    def route(self, instances: List[DefectInstance]) -> Route:
        """
        Build a combined skeleton from all instances and run Chinese Postman.
        """
        if not instances:
            return Route(waypoints=[], total_distance_px=0.0, covers_all_segments=True)

        all_r = np.concatenate([inst.skeleton_coords[:, 0] for inst in instances])
        all_c = np.concatenate([inst.skeleton_coords[:, 1] for inst in instances])
        H = int(all_r.max()) + 1
        W = int(all_c.max()) + 1

        skeleton = np.zeros((H, W), dtype=np.uint8)
        for inst in instances:
            skeleton[inst.skeleton_coords[:, 0], inst.skeleton_coords[:, 1]] = 255

        waypoints, eulerian = plan_route(skeleton)
        dist = route_distance_px(waypoints)

        return Route(
            waypoints=waypoints,
            total_distance_px=dist,
            covers_all_segments=eulerian,
        )

    def report(
        self,
        instances: List[DefectInstance],
        route: Route,
    ) -> Dict[str, Any]:
        """Aggregate per-image statistics."""
        if not instances:
            return {
                "num_instances": 0,
                "num_hairline": 0,
                "num_moderate": 0,
                "num_severe": 0,
                "mean_width_px": 0.0,
                "total_skeleton_px": 0.0,
                "route_waypoints": 0,
                "route_distance_px": 0.0,
                "route_eulerian": True,
            }
        return {
            "num_instances": len(instances),
            "num_hairline": sum(1 for i in instances if i.severity == "hairline"),
            "num_moderate": sum(1 for i in instances if i.severity == "moderate"),
            "num_severe": sum(1 for i in instances if i.severity == "severe"),
            "mean_width_px": float(
                np.mean([i.mean_width_px for i in instances])
            ),
            "total_skeleton_px": float(
                sum(i.skeleton_length_px for i in instances)
            ),
            "route_waypoints": len(route.waypoints),
            "route_distance_px": route.total_distance_px,
            "route_eulerian": route.covers_all_segments,
        }

    # ------------------------------------------------------------------ #
    # Convenience wrappers
    # ------------------------------------------------------------------ #

    def run_bgr(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """Convert BGR→gray then run the full pipeline (incl. routing)."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        result = self.run(gray)
        result["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
        m = result["mask"]
        result["crack_pixel_fraction"] = float(m.sum()) / float(m.size)
        return result

    def detect_bgr(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Run preprocess → mask → instances only (no routing).

        Faster than run_bgr(); use for batch statistics.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        stages    = self.preprocess(gray)
        m         = self.mask(stages[-1])
        insts     = self.instances(m)
        runtime   = (time.perf_counter() - t0) * 1000.0
        empty_rt  = Route(waypoints=[], total_distance_px=0.0,
                          covers_all_segments=True)
        return {
            "stages": stages,
            "mask": m,
            "instances": insts,
            "route": empty_rt,
            "report": self.report(insts, empty_rt),
            "runtime_ms": runtime,
            "crack_pixel_fraction": float(m.sum()) / float(m.size),
        }
