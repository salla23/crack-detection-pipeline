"""
Defect-detection super-system.

Concrete subclasses (siblings under DefectPipeline)
----------------------------------------------------
  crack.CrackPipeline        Road-surface cracks, CrackForest — IMPLEMENTED
  sem.SemDefectPipeline      Wafer-surface defects, WM-811K — STUB
  aerial.AerialCrackPipeline UAV / drone cracks, DronePavSeg — STUB

Public API
----------
    from src.defect_detection import DefectPipeline, DefectInstance, Route
    from src.defect_detection.crack import CrackPipeline
    from src.defect_detection.sem import SemDefectPipeline      # stub
    from src.defect_detection.aerial import AerialCrackPipeline # stub
"""
from .base import DefectInstance, DefectPipeline, Route
