"""QC running at a coarser magnification than detection."""

import numpy as np
import pytest
from PIL import Image

from smear2cell import ArraySlideReader, SlideProcessor
from smear2cell.config import ExecutionConfig, TilingConfig
from smear2cell.detection import CallableDetector, Detection, OtsuNucleiDetector
from smear2cell.exceptions import ConfigurationError
from smear2cell.geometry import Tile
from smear2cell.qc import BrightnessQC, QCResult, QualityCheck
from smear2cell.tiling import qc_view


def _pyramid_reader():
    """Two-level slide: level 0 = 1024x1024, level 1 = 512x512 (downsample 2)."""
    rng = np.random.default_rng(0)
    l0 = rng.integers(0, 255, (1024, 1024, 3), dtype=np.uint8)
    l1 = np.asarray(Image.fromarray(l0).resize((512, 512)))
    return ArraySlideReader.from_levels([l0, l1], downsamples=[1.0, 2.0], objective_power=40.0)


def test_tilingconfig_qc_override_validation():
    with pytest.raises(ConfigurationError):
        TilingConfig(qc_level=1, qc_magnification=20)
    assert not TilingConfig().has_qc_override
    assert TilingConfig(qc_level=1).has_qc_override
    assert TilingConfig(qc_magnification=10).has_qc_override


def test_qc_view_same_footprint_coarser_read():
    tile = Tile(index=3, x0=100, y0=200, width=256, height=256, level=0, downsample=1.0)
    view = qc_view(tile, qc_level=2, qc_downsample=4.0)
    assert view.index == 3
    assert view.read_location == (100, 200)          # same footprint origin
    assert view.footprint == tile.footprint          # same level-0 extent
    assert view.read_size == (64, 64)                # 256 / 4 -> coarse read
    assert view.level == 2 and view.downsample == 4.0


def test_qc_reads_coarse_detection_reads_full(monkeypatch):
    reader = _pyramid_reader()
    proc = SlideProcessor(
        reader,
        tiling=TilingConfig(tile_size=512, overlap=0, level=0, qc_level=1),
        execution=ExecutionConfig(batch_size=4, num_workers=2),
    )
    proc.get_thumbnail(2048)  # warm the thumbnail so the spy only sees tile reads

    # record the level of every read_region call
    levels: list[int] = []
    orig = reader.read_region

    def spy(location, level, size):
        levels.append(level)
        return orig(location, level, size)

    monkeypatch.setattr(reader, "read_region", spy)

    sel = proc.select_tiles(qc=[BrightnessQC(low=0, high=256)], tissue=None)
    # QC read every tile at level 1 (the coarse QC level), not level 0
    assert levels and all(lv == 1 for lv in levels)
    # accepted tiles are the detection-level tiles (level 0), ready for full-res detection
    assert all(t.level == 0 for t in sel.accepted)

    levels.clear()
    proc.detect_cells(sel, OtsuNucleiDetector(min_area=50))
    # detection reads the survivors at full resolution (level 0)
    assert levels and all(lv == 0 for lv in levels)


def test_qc_magnification_rejection_excludes_from_detection():
    reader = _pyramid_reader()
    proc = SlideProcessor(
        reader,
        tiling=TilingConfig(tile_size=512, overlap=0, level=0, qc_level=1),
        execution=ExecutionConfig(batch_size=4, num_workers=2),
    )

    class RejectAll(QualityCheck):
        name = "reject"

        def evaluate(self, image):
            # sanity: QC sees the coarse (downsampled) tile
            assert image.shape[0] <= 512
            return QCResult(passed=False, reason="no", method=self.name)

    sel = proc.select_tiles(qc=[RejectAll()], tissue=None)
    assert len(sel.accepted) == 0
    dets = proc.detect_cells(sel, CallableDetector(lambda im: [Detection(bbox=(0, 0, 5, 5))]))
    assert len(dets) == 0


def test_process_coarse_qc_matches_two_stage():
    def mk():
        reader = _pyramid_reader()
        return SlideProcessor(
            reader,
            tiling=TilingConfig(tile_size=512, overlap=0, level=0, qc_level=1),
            execution=ExecutionConfig(batch_size=4, num_workers=2),
        )

    def det():
        return OtsuNucleiDetector(min_area=50)

    def qc():
        return [BrightnessQC(low=0, high=256)]

    p1 = mk()
    two_stage = p1.detect_cells(p1.select_tiles(qc=qc(), tissue=None), det())

    import tempfile

    p2 = mk()
    with tempfile.TemporaryDirectory() as d:
        res = p2.process(det(), output_dir=d, qc=qc(), tissue=None, crop_size=32)
    assert len(two_stage) == len(res.detections)
    # metadata records both resolutions
    assert res.detections.metadata["level"] == 0
    assert res.detections.metadata["qc_level"] == 1


def test_default_no_override_still_single_level(monkeypatch):
    reader = _pyramid_reader()
    proc = SlideProcessor(
        reader,
        tiling=TilingConfig(tile_size=512, level=0),  # no qc override
        execution=ExecutionConfig(batch_size=4, num_workers=2),
    )
    levels: list[int] = []
    orig = reader.read_region
    monkeypatch.setattr(
        reader, "read_region", lambda loc, lv, sz: (levels.append(lv), orig(loc, lv, sz))[1]
    )
    proc.select_tiles(qc=[BrightnessQC(low=0, high=256)], tissue=None)
    assert levels and all(lv == 0 for lv in levels)  # QC at detection level (0)
