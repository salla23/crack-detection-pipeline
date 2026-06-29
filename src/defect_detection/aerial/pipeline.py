"""
Aerial / UAV crack-detection pipeline (stub).

Intended dataset
----------------
DronePavSeg  (UAV pavement crack segmentation)
  High-altitude drone imagery of road-surface cracks; pixel-level annotations.
  Complements CrackForest (ground-level, fixed camera) with variable scale,
  oblique angle, and motion blur typical of UAV acquisition.
  arXiv: 2305.xxxxx  (see also CrackSeg9k and UAVid for related splits).

Alternatively: CrackTree260, CFD (Crack Forest Dataset aerial extension),
or Crack500 UAV subset.

Design intent
-------------
The aerial subclass handles challenges absent from ground-level imagery:

  preprocess()  — CLAHE (shared with CrackPipeline) + scale-space pyramid to
                  handle crack width variation across flight altitudes; optional
                  undistortion for fisheye lenses common on compact UAV cameras.
  mask()        — DoG thresholding (same family as CrackPipeline) or a
                  lightweight CNN backbone fine-tuned on DronePavSeg; Otsu
                  threshold as CPU-only fallback.
  instances()   — identical to CrackPipeline.instances() (8-CC → skeletonize
                  → EDT width); severity may reference physical scale via the
                  UAV flight-altitude EXIF tag.
  route()       — Chinese Postman over the projected crack graph (same routing
                  module as CrackPipeline); waypoints expressed in GPS
                  coordinates via the ground-sample-distance calibration.
  report()      — crack density per GPS tile, total linear crack length in
                  metres, and recommended re-survey altitude.

Sibling relationship
--------------------
AerialCrackPipeline shares DefectInstance / Route with CrackPipeline; the
routing module (src/defect_detection/crack/routing.py) is reused directly,
since the Chinese-Postman graph structure is identical regardless of
acquisition altitude.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from ..base import DefectInstance, DefectPipeline, Route


class AerialCrackPipeline(DefectPipeline):
    """
    UAV / aerial crack-detection pipeline (DronePavSeg) — not yet implemented.

    Raises NotImplementedError on all abstract methods until the
    implementation is added.
    """

    def preprocess(self, gray: np.ndarray) -> Tuple[np.ndarray, ...]:
        raise NotImplementedError(
            "AerialCrackPipeline.preprocess: implement CLAHE + scale-space "
            "pyramid for variable-altitude UAV imagery."
        )

    def mask(self, preprocessed: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "AerialCrackPipeline.mask: DoG threshold or lightweight CNN "
            "fine-tuned on DronePavSeg; Otsu as CPU-only fallback."
        )

    def instances(self, mask: np.ndarray) -> List[DefectInstance]:
        raise NotImplementedError(
            "AerialCrackPipeline.instances: 8-CC → skeletonize → EDT width "
            "(reuse crack/localize.py); map pixel widths to metres via GSD."
        )

    def route(self, instances: List[DefectInstance]) -> Route:
        raise NotImplementedError(
            "AerialCrackPipeline.route: reuse crack/routing.py Chinese-Postman "
            "planner; project waypoints to GPS coordinates via GSD calibration."
        )

    def report(
        self,
        instances: List[DefectInstance],
        route: Route,
    ) -> Dict[str, Any]:
        raise NotImplementedError(
            "AerialCrackPipeline.report: crack density per GPS tile, total "
            "linear crack length in metres, recommended re-survey altitude."
        )
