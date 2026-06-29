"""
Abstract base for all defect-detection pipelines.

Concrete subclasses (CrackPipeline, SemDefectPipeline, …) implement five
abstract methods and inherit a ready-made ``run()`` orchestrator.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class DefectInstance:
    """Geometry of a single connected defect instance."""

    label: int
    area_px: int
    bbox: Tuple[int, int, int, int]       # (row_min, col_min, row_max, col_max)
    skeleton_length_px: float
    mean_width_px: float
    max_width_px: float
    severity: str                          # "hairline" | "moderate" | "severe"
    skeleton_coords: np.ndarray = field(repr=False)  # (N, 2) int array


@dataclass
class Route:
    """Ordered traversal that covers every defect segment."""

    waypoints: List[Tuple[int, int]]       # (row, col) ordered stops
    total_distance_px: float               # sum of Euclidean step lengths
    covers_all_segments: bool              # True = Eulerian circuit; False = DFS fallback


class DefectPipeline(ABC):
    """
    Abstract pipeline: preprocess → mask → instances → route → report.

    Subclasses override the five abstract methods.  Call ``run(gray)`` to
    execute the full chain and receive a results dict.
    """

    @abstractmethod
    def preprocess(self, gray: np.ndarray) -> Tuple[np.ndarray, ...]:
        """
        Domain-specific pre-processing.

        Returns a tuple of intermediate images (first = most raw, last =
        the representation that ``mask()`` consumes).
        """

    @abstractmethod
    def mask(self, preprocessed: np.ndarray) -> np.ndarray:
        """Produce a boolean defect mask (True = defect pixel)."""

    @abstractmethod
    def instances(self, mask: np.ndarray) -> List[DefectInstance]:
        """Label connected components and extract per-instance geometry."""

    @abstractmethod
    def route(self, instances: List[DefectInstance]) -> Route:
        """Plan a traversal that covers every defect segment."""

    @abstractmethod
    def report(
        self,
        instances: List[DefectInstance],
        route: Route,
    ) -> Dict[str, Any]:
        """Aggregate per-run statistics for downstream use."""

    def run(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        Execute the full pipeline and return a results dict.

        Keys: stages, mask, instances, route, report.
        """
        stages = self.preprocess(gray)
        final = stages[-1]
        m = self.mask(final)
        insts = self.instances(m)
        rt = self.route(insts)
        return {
            "stages": stages,
            "mask": m,
            "instances": insts,
            "route": rt,
            "report": self.report(insts, rt),
        }
