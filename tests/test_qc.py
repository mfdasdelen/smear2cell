import numpy as np
import pytest

from smear2cell.geometry import Tile
from smear2cell.io.base import Thumbnail
from smear2cell.qc import (
    BlurQC,
    BrightnessQC,
    CompositeQC,
    OtsuTissueDetector,
    QCResult,
    QualityCheck,
    SaturationQC,
    apply_qc,
    tile_tissue_fraction,
)


def _solid(value, size=64):
    return np.full((size, size, 3), value, np.uint8)


def test_brightness_pass_and_fail():
    qc = BrightnessQC(low=100, high=240)
    assert qc.evaluate(_solid(180)).passed
    dark = qc.evaluate(_solid(20))
    assert not dark.passed and dark.reason == "too dark"
    bright = qc.evaluate(_solid(250))
    assert not bright.passed and bright.reason == "too bright"


def test_brightness_result_is_truthy():
    res = BrightnessQC().evaluate(_solid(180))
    assert bool(res) is True
    assert res.metrics["mean_brightness"] == pytest.approx(180, abs=1)


def test_saturation():
    qc = SaturationQC(min_saturation=0.1)
    gray = _solid(128)  # zero saturation
    assert not qc.evaluate(gray).passed
    colorful = np.zeros((32, 32, 3), np.uint8)
    colorful[..., 0] = 200  # pure-ish red -> high saturation
    assert qc.evaluate(colorful).passed


def test_blur_detects_flat_vs_textured():
    flat = _solid(128)
    assert not BlurQC(min_variance=10).evaluate(flat).passed
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    assert BlurQC(min_variance=10).evaluate(noisy).passed


def test_apply_qc_short_circuits_expensive_checks():
    calls = {"n": 0}

    class Counter(QualityCheck):
        name = "counter"

        def evaluate(self, image):
            calls["n"] += 1
            return QCResult(passed=True, method=self.name)

    # Brightness fails on a dark tile, so the Counter must never run.
    images = [_solid(10), _solid(180)]
    results = apply_qc([BrightnessQC(low=100, high=240), Counter()], images)
    assert results[0].passed is False
    assert results[1].passed is True
    assert calls["n"] == 1  # only the passing tile reached the Counter


def test_apply_qc_records_failed_method():
    res = apply_qc([BrightnessQC(low=100, high=240)], [_solid(10)])[0]
    assert res.failed_methods == ["brightness"]
    assert "brightness" in res.reason


def test_apply_qc_no_checks_passes_all():
    results = apply_qc([], [_solid(0), _solid(255)])
    assert all(r.passed for r in results)


def test_custom_qc_duck_typed():
    class RedQC(QualityCheck):
        name = "red"

        def evaluate(self, image):
            red = float(image[..., 0].mean())
            return QCResult(passed=red > 100, score=red, method=self.name)

    red_tile = _solid(0)
    red_tile[..., 0] = 200
    assert RedQC().evaluate(red_tile).passed
    assert not RedQC().evaluate(_solid(0)).passed


def test_composite_qc():
    comp = CompositeQC([BrightnessQC(low=100, high=240), SaturationQC(min_saturation=0.0)])
    assert comp.evaluate(_solid(180)).passed
    assert not comp.evaluate(_solid(10)).passed


def test_tissue_fraction_geometry():
    # thumbnail 100x100 at scale 0.1 (slide 1000x1000); tissue in top-left quadrant
    mask = np.zeros((100, 100), np.uint8)
    mask[:50, :50] = 255
    thumb = Thumbnail(image=np.zeros((100, 100, 3), np.uint8), scale_x=0.1, scale_y=0.1, level=0)
    inside = Tile(index=0, x0=0, y0=0, width=200, height=200, downsample=1.0)
    outside = Tile(index=1, x0=600, y0=600, width=200, height=200, downsample=1.0)
    assert tile_tissue_fraction(mask, inside, thumb.scale_x, thumb.scale_y) == pytest.approx(1.0, abs=0.05)
    assert tile_tissue_fraction(mask, outside, thumb.scale_x, thumb.scale_y) == 0.0


def test_otsu_tissue_detector_runs():
    # requires opencv; produces a mask separating a dark region from white background
    img = np.full((100, 100, 3), 245, np.uint8)
    img[20:80, 20:80] = 30
    mask = OtsuTissueDetector(min_area_frac=0.0).detect(img)
    assert mask.shape == (100, 100)
    assert mask[50, 50] == 255  # dark region flagged as tissue
