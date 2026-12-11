"""Peripheral-blood QC: edge-density check, compact model QC, and the preset.

Mechanics + sensible behaviour on synthetic tiles (real dataset performance is
validated separately). All need OpenCV (installed in the smear2cell env).
"""

import numpy as np
import pytest

from smear2cell.qc import (
    BloodTileQC,
    BlurQC,
    BrightnessQC,
    EdgeDensityQC,
    QualityCheck,
    peripheral_blood_qc,
)


def _blank(value=250, size=128):
    return np.full((size, size, 3), value, np.uint8)


def _edgy(size=192, seed=0):
    """A mid-brightness, edge-rich tile: many RBC-like discs on a light field.

    Mimics a good peripheral-blood monolayer — mean brightness lands in the ~200-215
    band with plentiful cell-boundary edges and sharp focus.
    """
    import cv2

    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 235, np.uint8)
    for _ in range(120):
        c = (int(rng.integers(6, size - 6)), int(rng.integers(6, size - 6)))
        cv2.circle(img, c, int(rng.integers(5, 8)), (175, 165, 180), -1)
    for _ in range(4):  # a few darker WBC nuclei
        c = (int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10)))
        cv2.circle(img, c, 9, (110, 60, 140), -1)
    return img


def test_edge_density_blank_vs_edgy():
    qc = EdgeDensityQC(min_edge_density=0.02)
    blank = qc.evaluate(_blank())
    assert not blank.passed and blank.reason == "too few cells (sparse)"
    assert blank.metrics["edge_density"] == pytest.approx(0.0, abs=1e-3)
    edgy = qc.evaluate(_edgy())
    assert edgy.passed and edgy.score > 0.02


def test_edge_density_validation():
    with pytest.raises(ValueError):
        EdgeDensityQC(min_edge_density=0.5, max_edge_density=0.2)


def test_blood_tile_qc_rejects_empty_accepts_cellular():
    qc = BloodTileQC(threshold=0.5)
    empty = qc.evaluate(_blank(250))
    assert not empty.passed          # near-white empty tile -> low quality
    assert 0.0 <= empty.score <= 1.0
    assert set(["score", "brightness", "edge_density", "blur_lap", "contrast"]).issubset(
        empty.metrics
    )
    cellular = qc.evaluate(_edgy())
    assert cellular.passed           # mid-bright, edge-rich, in-focus -> good
    assert cellular.score > empty.score


def test_blood_tile_qc_threshold_effect():
    # a partly-populated tile scores in the interior of (0, 1)
    import cv2

    rng = np.random.default_rng(0)
    sparse = np.full((192, 192, 3), 232, np.uint8)
    for _ in range(10):
        c = (int(rng.integers(8, 184)), int(rng.integers(8, 184)))
        cv2.circle(sparse, c, 6, (175, 165, 180), -1)
    s = BloodTileQC().evaluate(sparse).score
    # passed iff score >= threshold: bracket the score
    assert BloodTileQC(threshold=max(0.01, s - 0.05)).evaluate(sparse).passed
    assert not BloodTileQC(threshold=min(0.99, s + 0.05)).evaluate(sparse).passed
    with pytest.raises(ValueError):
        BloodTileQC(threshold=1.5)


def test_blood_tile_qc_is_deterministic():
    img = _edgy()
    a = BloodTileQC().evaluate(img).score
    b = BloodTileQC().evaluate(img).score
    assert a == b


def test_peripheral_blood_preset_composition():
    checks = peripheral_blood_qc()
    assert [type(c) for c in checks] == [BrightnessQC, EdgeDensityQC, BlurQC]
    assert all(isinstance(c, QualityCheck) for c in checks)
    # defaults reflect the dataset-tuned operating point
    assert checks[0].low == 192.0 and checks[0].high == 225.0
    assert checks[1].min_edge_density == pytest.approx(0.024)
    assert checks[2].min_variance == pytest.approx(18.0)


def test_preset_runs_through_apply_qc():
    from smear2cell.qc import apply_qc

    results = apply_qc(peripheral_blood_qc(), [_blank(250), _edgy()])
    assert not results[0].passed      # empty rejected
    assert results[1].passed          # cellular kept
