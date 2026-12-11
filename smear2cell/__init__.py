"""smear2cell — hematology whole-slide images to quality-controlled single-cell crops.

Three composable stages, one :class:`SlideProcessor`:

1. **Tile selection + QC** — :meth:`SlideProcessor.select_tiles`
2. **Cell detection**      — :meth:`SlideProcessor.detect_cells`
3. **Dedup + extraction**  — :meth:`SlideProcessor.extract_cells`

Quick start::

    import smear2cell
    from smear2cell.qc import BrightnessQC
    from smear2cell.detection import YOLODetector

    with smear2cell.SlideProcessor("slide.svs") as proc:
        tiles = proc.select_tiles(qc=[BrightnessQC(low=120, high=250)])
        detections = proc.detect_cells(tiles, YOLODetector("cell_detector.pt"))
        detections.save("slide.h5")
        cells = proc.extract_cells(detections, output_dir="cells/", crop_size=144)

The subpackages :mod:`smear2cell.qc` and :mod:`smear2cell.detection` hold the
pluggable QC checks and detectors; both are also exposed here as ``smear2cell.qc``
and ``smear2cell.detection`` for the documented ``smear2cell.qc.BrightnessQC`` style.
"""

from __future__ import annotations

from . import detection, qc
from ._version import __version__
from .celltable import CellTable
from .config import CropConfig, ExecutionConfig, TilingConfig
from .detection import Detection, Detector
from .detections import Detections
from .device import resolve_device
from .exceptions import (
    ConfigurationError,
    MissingDependencyError,
    SlideReadError,
    Smear2CellError,
    UnsupportedSlideError,
)
from .geometry import SlideGeometry, Tile
from .io import ArraySlideReader, SlideReader, Thumbnail, open_slide, register_reader
from .logging_utils import configure_logging
from .processor import ProcessResult, SlideProcessor, TileSelection

__all__ = [
    "__version__",
    # top-level pipeline
    "SlideProcessor",
    "TileSelection",
    "ProcessResult",
    "Detections",
    "CellTable",
    # config
    "TilingConfig",
    "ExecutionConfig",
    "CropConfig",
    # geometry / io
    "Tile",
    "SlideGeometry",
    "SlideReader",
    "ArraySlideReader",
    "Thumbnail",
    "open_slide",
    "register_reader",
    # detection primitives
    "Detection",
    "Detector",
    # subpackages
    "qc",
    "detection",
    # logging + errors
    "configure_logging",
    "resolve_device",
    "Smear2CellError",
    "SlideReadError",
    "UnsupportedSlideError",
    "MissingDependencyError",
    "ConfigurationError",
]
