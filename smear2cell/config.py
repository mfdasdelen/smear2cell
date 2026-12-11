"""Configuration objects.

Rather than scattering dozens of keyword arguments across method signatures, the
package groups related settings into small, validated dataclasses:

* :class:`TilingConfig`  — how the slide is divided into tiles.
* :class:`ExecutionConfig` — batching / parallelism / device knobs, shared by the
  QC, detection and extraction stages.
* :class:`CropConfig` — how single-cell crops are cut and written.

All are plain dataclasses (easy to construct, ``replace``, serialise) and validate
themselves on construction.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Literal

from .exceptions import ConfigurationError


def _default_workers() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS / Windows
        n = os.cpu_count() or 4
    return max(1, n - 2)


@dataclass
class TilingConfig:
    """Defines the tile grid over a slide.

    ``tile_size`` and ``overlap`` are expressed in **read-level pixels** — the
    resolution the detector sees. Choose the read resolution with *either* ``level``
    (an explicit pyramid level) *or* ``magnification`` (snapped to the nearest level).
    Leaving both as ``None`` reads at level 0 (full resolution).

    Quality control can run at a **coarser** resolution than detection to read far
    less data (a big speed-up on pyramidal / DZI slides). Set ``qc_level`` or
    ``qc_magnification`` to override the QC resolution; leaving both ``None`` (the
    default) runs QC at the same resolution as detection. QC still judges the same
    spatial tiles — it just reads a downsampled view of each tile's footprint, and
    detection then reads only the accepted tiles at full ``level``/``magnification``.
    """

    tile_size: int = 512
    overlap: int = 0
    level: int | None = None
    magnification: float | None = None
    qc_level: int | None = None
    qc_magnification: float | None = None

    def __post_init__(self) -> None:
        if self.tile_size <= 0:
            raise ConfigurationError("tile_size must be positive.")
        if not 0 <= self.overlap < self.tile_size:
            raise ConfigurationError("overlap must be in [0, tile_size).")
        if self.level is not None and self.magnification is not None:
            raise ConfigurationError("Set either level or magnification, not both.")
        if self.qc_level is not None and self.qc_magnification is not None:
            raise ConfigurationError("Set either qc_level or qc_magnification, not both.")

    @property
    def stride(self) -> int:
        """Step between adjacent tiles in read-level pixels."""
        return self.tile_size - self.overlap

    @property
    def has_qc_override(self) -> bool:
        """True if QC should run at a different resolution than detection."""
        return self.qc_level is not None or self.qc_magnification is not None


@dataclass
class ExecutionConfig:
    """Batching, parallelism and device settings shared across stages.

    * ``batch_size`` — tiles (or crops) processed per batch; also the GPU batch.
    * ``num_workers`` — worker threads for slide I/O (reading tiles / crops).
    * ``prefetch`` — number of batches to read ahead of the consumer.
    * ``device`` — compute device string passed through to model-based QC and
      detectors (e.g. ``"cuda:0"``, ``"cpu"``, or an Ultralytics device id).
    """

    batch_size: int = 32
    num_workers: int = field(default_factory=_default_workers)
    prefetch: int = 2
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ConfigurationError("batch_size must be positive.")
        if self.num_workers < 1:
            raise ConfigurationError("num_workers must be >= 1.")
        if self.prefetch < 1:
            raise ConfigurationError("prefetch must be >= 1.")


@dataclass
class CropConfig:
    """How single-cell crops are cut from the slide and written to disk.

    Give the crop size in pixels (``crop_size``) or, when the slide reports a
    micron-per-pixel resolution, in microns (``crop_size_um``) — not both. With
    neither, crops are 144 px.
    ``context`` optionally pads bounding-box crops (``mode="bbox"``) by a fraction
    of the box size. ``output_size`` resizes every crop to a fixed square after
    cutting (handy for feeding a downstream encoder). ``save_masks`` writes each cell's
    segmentation outline as a binary PNG aligned with its crop.
    """

    crop_size: int | None = None
    crop_size_um: float | None = None
    mode: Literal["center", "bbox"] = "center"
    context: float = 0.0
    output_size: int | None = None
    image_format: str = "png"
    jpeg_quality: int = 95
    pad_value: tuple[int, int, int] = (255, 255, 255)
    #: also write ``<crop>_mask.png`` (the cell outline, aligned with the crop) for
    #: detections that carry a segmentation polygon
    save_masks: bool = False

    def __post_init__(self) -> None:
        if self.crop_size is None and self.crop_size_um is None:
            self.crop_size = 144
        elif self.crop_size is not None and self.crop_size_um is not None:
            raise ConfigurationError(
                "Specify either crop_size (pixels) or crop_size_um (microns), not both."
            )
        if self.crop_size is not None and self.crop_size <= 0:
            raise ConfigurationError("crop_size must be positive.")
        if self.crop_size_um is not None and self.crop_size_um <= 0:
            raise ConfigurationError("crop_size_um must be positive.")
        if self.mode not in ("center", "bbox"):
            raise ConfigurationError("mode must be 'center' or 'bbox'.")
        if self.context < 0:
            raise ConfigurationError("context must be >= 0.")
        if self.output_size is not None and self.output_size <= 0:
            raise ConfigurationError("output_size must be positive.")
        self.image_format = self.image_format.lower().lstrip(".")
        if self.image_format not in ("png", "jpg", "jpeg", "webp"):
            raise ConfigurationError(
                f"unsupported image_format {self.image_format!r}; use png/jpg/webp."
            )

    def as_dict(self) -> dict:
        return asdict(self)
