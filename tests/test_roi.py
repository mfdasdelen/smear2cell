"""Smear-aware ROI selection on a synthetic wedge smear."""

import numpy as np
import pytest

from smear2cell import ArraySlideReader, ExecutionConfig, SlideProcessor, TilingConfig
from smear2cell.roi import SmearROISelector
from smear2cell.tiling import build_tile_grid, iter_tile_batches

STAIN = np.array([110, 60, 150], np.float32)


def wedge_smear(h=4096, w=1536, seed=0):
    """Thick at the top, thinning downwards, breaking into streaks at the bottom end."""
    rng = np.random.default_rng(seed)
    y = np.arange(h)[:, None].astype(np.float32)
    density = np.clip(1.0 - (y - 200) / 3000, 0.08, 1.0) * ((y > 200) & (y < 3600))
    fingers = (np.arange(w) // 48) % 2 == 0                       # streaks in the last stretch
    density = np.where((y > 3200) & ~fingers[None, :], 0.0, density)
    density = np.broadcast_to(density, (h, w)).copy()
    img = 245 - density[..., None] * (245 - STAIN) * 0.9
    for _ in range(1500):                                          # nucleus-like dots
        cy, cx = rng.integers(220, 3580), rng.integers(10, w - 10)
        if density[cy, cx] > 0:
            img[cy - 5:cy + 5, cx - 5:cx + 5] = (90, 30, 140)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def smear_reader():
    return ArraySlideReader(wedge_smear(), mpp=1.0, slide_id="wedge")


def test_roi_map_finds_direction_and_thinning_zone(smear_reader):
    roi = SmearROISelector(specimen="bm", analysis_px=8, num_workers=2)
    m = roi.build_map(smear_reader, 64, smear_reader.thumbnail(1024))
    assert m.geometry.vertical and not m.geometry.reversed  # start at the top
    rows = np.nonzero(m.smear.any(1))[0]
    best_row = np.unravel_index(np.nanargmax(m.score), m.score.shape)[0]
    # the best fields lie in the last third of the smear (thin end), not at the thick start
    assert best_row > rows.min() + 0.66 * (rows.max() - rows.min())


def test_research_keeps_fraction(smear_reader):
    roi = SmearROISelector(mode="research", keep_fraction=0.25, analysis_px=8, num_workers=2)
    m = roi.build_map(smear_reader, 64, smear_reader.thumbnail(1024))
    tiles = build_tile_grid(smear_reader.geometry, TilingConfig(tile_size=64))
    kept, dropped = m.select(tiles)
    on_smear = np.isfinite(m.tile_scores(tiles)).sum()
    assert abs(len(kept) - 0.25 * on_smear) <= 1
    assert len(kept) + len(dropped) == len(tiles)


def test_clinical_process_stops_at_target(smear_reader, tmp_path):
    pytest.importorskip("cv2")
    from smear2cell.detection import OtsuNucleiDetector

    roi = SmearROISelector(mode="clinical", target_cells=30, analysis_px=8, num_workers=2)
    with SlideProcessor(smear_reader, tiling=TilingConfig(tile_size=256),
                        execution=ExecutionConfig(batch_size=4, num_workers=2)) as proc:
        res = proc.process(OtsuNucleiDetector(min_area=20), output_dir=tmp_path, roi=roi,
                           crop_size=32)
    info = res.roi.info
    assert len(res.detections) >= 30
    assert len(res.detections) < 60  # stops within one tile of the target, not one batch
    assert info["n_read"] < info["n_queued"]  # stopped early, best tiles first


def test_tile_stream_can_stop_early():
    reader = ArraySlideReader(np.full((2048, 2048, 3), 200, np.uint8))
    tiles = build_tile_grid(reader.geometry, TilingConfig(tile_size=64))
    stream = iter_tile_batches(reader, tiles, ExecutionConfig(batch_size=4, num_workers=2, prefetch=1))
    first = next(stream)
    stream.close()  # must not deadlock while the reader thread has batches queued
    assert len(first[0]) == 4


def test_clinical_stop_counts_duplicates_once():
    """A cell seen by two overlapping tiles counts once toward the clinical target."""
    from smear2cell.detection import Detection
    from smear2cell.geometry import Tile
    from smear2cell.processor import _clinical_stop

    a = Tile(index=0, x0=0, y0=0, width=128, height=128)
    b = Tile(index=1, x0=100, y0=0, width=128, height=128)   # overlaps a by 28 px
    c = Tile(index=2, x0=400, y0=0, width=128, height=128)
    shared = (105, 10, 120, 25)                               # global box seen by a and b
    processed = [
        (a, [Detection(bbox=shared), Detection(bbox=(10, 10, 25, 25))], 100.0),
        (b, [Detection(bbox=(5, 10, 20, 25)), Detection(bbox=(60, 60, 75, 75))], 100.0),
        (c, [Detection(bbox=(10, 10, 25, 25))], 100.0),
    ]
    # raw count reaches 4 at tile b, but only 3 cells are unique there -> continue to c
    assert _clinical_stop(processed, floor=0.0, target=4, iou_thresh=0.5) == 2
    assert _clinical_stop(processed, floor=0.0, target=3, iou_thresh=0.5) == 1
    assert _clinical_stop(processed, floor=0.0, target=9, iou_thresh=0.5) is None


def test_particle_detection_rejects_ink_and_grey_bands():
    pytest.importorskip("scipy")
    from smear2cell.roi.particles import detect_particles

    img = np.full((400, 300, 3), 240, np.uint8)
    img[60:340, 30:270] = (205, 185, 215)                 # pale smear
    img[150:175, 100:130] = (70, 30, 120)                 # particle: dark purple clump
    img[250:270, 180:205] = (80, 35, 125)                 # second particle
    img[5:40, 200:290] = (5, 5, 5)                        # black ink on the glass
    img[60:75, 30:270] = (110, 110, 110)                  # grey thick start band
    found = detect_particles(img, um_per_px=25.0)
    assert len(found.areas_mm2) == 2                      # both particles, no ink, no band
    assert found.mask[160, 115] and found.mask[260, 190]
    assert not found.mask[20, 240] and not found.mask[67, 150]
