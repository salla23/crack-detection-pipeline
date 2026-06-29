"""
SEM / wafer-surface defect pipeline (stub).

Intended dataset
----------------
WM-811K Wafer Map (MIR Lab, NCTU)
  38,015 real wafer maps, 8 failure-pattern classes (Center, Donut, Edge-Loc,
  Edge-Ring, Loc, Near-Full, Scratch, Random) plus "None".
  DOI: 10.1109/TASE.2012.2218551
  Kaggle mirror: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map

Design intent (Define-Correct-First)
-------------------------------------
The SEM subclass implements the same five-stage contract as CrackPipeline but
tuned for die-level defect geometry:

  preprocess()  — adaptive histogram equalisation on the 8-bit wafer-map image;
                  no DoG needed (defect blobs are topologically simpler than cracks).
  mask()        — multi-class semantic mask from the WM-811K label map;
                  "correct" ground truth is used to define the defect region
                  rather than detected via classical thresholding.
  instances()   — connected components per failure class; severity proxy =
                  defect-area fraction of the die.
  route()       — not applicable for wafer maps (no spatial repair path);
                  returns an empty Route so the base contract is satisfied.
  report()      — failure-class label, defect density, and die yield estimate.

Sibling relationship
--------------------
SemDefectPipeline and CrackPipeline share DefectInstance / Route types and the
run() orchestrator from DefectPipeline, so batch runners and reporting layers
are polymorphic over both subclasses without modification.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from ..base import DefectInstance, DefectPipeline, Route


class SemDefectPipeline(DefectPipeline):
    """
    Wafer-surface defect pipeline (WM-811K) — not yet implemented.

    Raises NotImplementedError on all abstract methods until the
    implementation is added.
    """

    def preprocess(self, gray: np.ndarray) -> Tuple[np.ndarray, ...]:
        raise NotImplementedError(
            "SemDefectPipeline.preprocess: implement AHE + die-alignment "
            "normalisation for WM-811K wafer maps."
        )

    def mask(self, preprocessed: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "SemDefectPipeline.mask: load the WM-811K failure-pattern label "
            "and convert to a boolean defect mask."
        )

    def instances(self, mask: np.ndarray) -> List[DefectInstance]:
        raise NotImplementedError(
            "SemDefectPipeline.instances: label connected defect regions; "
            "severity = defect-area fraction of die area."
        )

    def route(self, instances: List[DefectInstance]) -> Route:
        # Wafer-map inspection does not require a spatial repair path;
        # return an empty route so the base contract is satisfied.
        return Route(waypoints=[], total_distance_px=0.0, covers_all_segments=True)

    def report(
        self,
        instances: List[DefectInstance],
        route: Route,
    ) -> Dict[str, Any]:
        raise NotImplementedError(
            "SemDefectPipeline.report: aggregate failure-class label, "
            "defect density, and die yield estimate."
        )
