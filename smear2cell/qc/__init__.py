"""Quality control: pluggable per-tile checks and thumbnail-level tissue detection.

Typical use::

    from smear2cell.qc import BrightnessQC, SaturationQC, ModelQC

    tiles = processor.select_tiles(qc=[BrightnessQC(low=120, high=250), SaturationQC()])

Custom checks only need to subclass :class:`QualityCheck` (or duck-type
``evaluate(image) -> QCResult``).
"""

from __future__ import annotations

from .base import QCResult, QualityCheck, TileQCResult
from .blood import BloodTileQC, EdgeDensityQC, peripheral_blood_qc
from .composite import CompositeQC, apply_qc
from .filters import BlurQC, BrightnessQC, SaturationQC
from .tissue import (
    OtsuTissueDetector,
    TissueDetector,
    filter_tiles_by_tissue,
    tile_tissue_fraction,
)

__all__ = [
    "QCResult",
    "TileQCResult",
    "QualityCheck",
    "BrightnessQC",
    "SaturationQC",
    "BlurQC",
    "EdgeDensityQC",
    "BloodTileQC",
    "peripheral_blood_qc",
    "CompositeQC",
    "apply_qc",
    "TissueDetector",
    "OtsuTissueDetector",
    "filter_tiles_by_tissue",
    "tile_tissue_fraction",
    "ModelQC",
]


def __getattr__(name: str):
    # Lazy re-export so importing smear2cell.qc doesn't pull in Torch.
    if name == "ModelQC":
        from .model import ModelQC

        return ModelQC
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
