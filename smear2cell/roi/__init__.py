"""Smear-aware region-of-interest selection (where on the smear to look for cells).

    from smear2cell.roi import SmearROISelector

    roi = SmearROISelector(mode="clinical", specimen="bm")
    result = processor.process(detector, output_dir="cells/", roi=roi)
"""

from .features import CellGrid, compute_cell_grid
from .geometry import SmearGeometry, smear_geometry
from .selector import SPECIMENS, ROIMap, ScoreParams, SmearROISelector, smear_mask

__all__ = [
    "SmearROISelector",
    "ROIMap",
    "ScoreParams",
    "SPECIMENS",
    "CellGrid",
    "compute_cell_grid",
    "SmearGeometry",
    "smear_geometry",
    "smear_mask",
]
