import numpy as np
import pytest
from conftest import make_blob_image

from smear2cell import ArraySlideReader, Detections, SlideProcessor
from smear2cell.config import ExecutionConfig, TilingConfig
from smear2cell.detection import CallableDetector, Detection, OtsuNucleiDetector
from smear2cell.qc import BrightnessQC, QCResult, QualityCheck


def _make_processor(centers, size=(600, 800), tile=128, overlap=0):
    img, centers = make_blob_image(size=size, centers=centers, radius=14)
    reader = ArraySlideReader(img, mpp=0.25, objective_power=40.0, slide_id="p")
    return (
        SlideProcessor(
            reader,
            tiling=TilingConfig(tile_size=tile, overlap=overlap),
            execution=ExecutionConfig(batch_size=4, num_workers=2),
        ),
        centers,
    )


def test_select_tiles_no_qc_no_pixel_reads(monkeypatch):
    proc, _ = _make_processor([(100, 100)])
    reads = {"n": 0}
    orig = proc.reader.read_region

    def counting(*a, **k):
        reads["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(proc.reader, "read_region", counting)
    sel = proc.select_tiles(tissue=None)  # no QC, no tissue
    # thumbnail may read, but per-tile reads should not happen with no QC/tissue
    # (thumbnail of a single-level slide reads the level once)
    assert reads["n"] <= 1
    assert len(sel) == sel.n_total  # all tiles accepted


def test_select_detect_extract_flow(tmp_path):
    centers = [(150, 150), (400, 300), (600, 450)]
    proc, centers = _make_processor(centers, size=(600, 800))
    sel = proc.select_tiles(qc=[BrightnessQC(low=50, high=252)], tissue=None)
    assert len(sel) > 0
    dets = proc.detect_cells(sel, OtsuNucleiDetector(min_area=120))
    assert len(dets) >= len(centers)
    cells = proc.extract_cells(
        dets, output_dir=tmp_path / "cells", crop_size=48, deduplicate=True, iou_thresh=0.4
    )
    # every true cell should be recovered after dedup (allow a little slack)
    assert len(cells) >= len(centers)
    assert (tmp_path / "cells" / "p_cells.csv").exists()


def test_overlap_deduplication_recovers_unique_cells(tmp_path):
    # A blob at (96,96) sits fully inside the overlap of 4 tiles (origins {0,64}^2),
    # so each of those tiles detects the *whole* cell at identical global coords ->
    # multiple duplicate detections that dedup must collapse to exactly one.
    proc, _ = _make_processor([(96, 96)], size=(256, 256), tile=128, overlap=64)
    dets = proc.detect_cells(
        proc.select_tiles(tissue=None), OtsuNucleiDetector(min_area=120)
    )
    assert len(dets) >= 2  # the same cell detected in several overlapping tiles
    unique = dets.deduplicate(method="grid", iou_thresh=0.5)
    assert len(unique) == 1


def test_deepest_tile_removes_cut_copies_from_overlapping_tiles(tmp_path):
    # Tiles of 128 at x0 = 0/64/128. A blob spanning x 116..144 is whole only in the
    # middle tile; the outer two see it cut at x=128 and detect the pieces, which IoU
    # NMS keeps (a cut piece vs the whole blob is IoU < 0.6).
    proc, _ = _make_processor([(130, 60)], size=(128, 256), tile=128, overlap=64)
    dets = proc.detect_cells(proc.select_tiles(tissue=None), OtsuNucleiDetector(min_area=60))
    assert len(dets.deduplicate(iou_thresh=0.6)) >= 2
    keep = dets.dedup_indices(deepest_tile=True, iou_thresh=0.6)
    assert keep.size == 1
    x1, _, x2, _ = dets.bboxes[keep[0]]
    assert x1 < 120 and x2 > 140          # the whole blob survived


def test_extract_cells_links_detections_to_cell_ids(tmp_path):
    proc, _ = _make_processor([(96, 96)], size=(256, 256), tile=128, overlap=64)
    dets = proc.detect_cells(proc.select_tiles(tissue=None), OtsuNucleiDetector(min_area=120))
    cells = proc.extract_cells(dets, output_dir=tmp_path / "c", crop_size=48, iou_thresh=0.5)
    linked = np.nonzero(dets.cell_ids >= 0)[0]
    assert linked.size == len(cells) == 1 < len(dets)
    row = cells.rows[0]
    assert dets.cell_ids[linked[0]] == row["cell_id"]
    assert round(float(dets.centers[linked[0], 0])) == row["x"]


def test_all_tiles_fail_qc_gives_no_detections(tmp_path):
    proc, _ = _make_processor([(150, 150)])

    class RejectAll(QualityCheck):
        name = "reject"

        def evaluate(self, image):
            return QCResult(passed=False, reason="nope", method=self.name)

    sel = proc.select_tiles(qc=[RejectAll()], tissue=None)
    assert len(sel) == 0
    assert len(sel.rejected) == sel.n_total
    dets = proc.detect_cells(sel, OtsuNucleiDetector())
    assert len(dets) == 0
    cells = proc.extract_cells(dets, output_dir=tmp_path / "c")
    assert len(cells) == 0


def test_empty_slide_no_detections(tmp_path):
    img = np.full((400, 400, 3), 250, np.uint8)  # blank
    proc = SlideProcessor(ArraySlideReader(img, slide_id="blank"),
                          tiling=TilingConfig(tile_size=128))
    dets = proc.detect_cells(proc.select_tiles(tissue=None), OtsuNucleiDetector(min_area=200))
    assert len(dets) == 0
    # saving/loading empty detections works
    p = dets.save(tmp_path / "blank.h5")
    assert len(Detections.load(p)) == 0


def test_cache_tiles_avoids_reread(monkeypatch):
    proc, _ = _make_processor([(150, 150)])
    sel = proc.select_tiles(qc=[BrightnessQC(low=50, high=252)], tissue=None, cache_tiles=True)
    assert sel._cache is not None
    reads = {"n": 0}
    orig = proc.reader.read_region

    def counting(*a, **k):
        reads["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(proc.reader, "read_region", counting)
    proc.detect_cells(sel, OtsuNucleiDetector(min_area=120))
    assert reads["n"] == 0  # detection reused cached tiles


def test_process_end_to_end(tmp_path):
    proc, centers = _make_processor([(150, 150), (400, 300)], size=(600, 800))
    res = proc.process(
        OtsuNucleiDetector(min_area=120),
        output_dir=tmp_path / "out",
        qc=[BrightnessQC(low=50, high=252)],
        tissue=None,
        crop_size=48,
        iou_thresh=0.4,
        save_detections=True,
        save_overlay=True,
    )
    assert len(res.detections) >= 1
    assert len(res.cells) >= 1
    assert res.detections_path.exists()
    assert (tmp_path / "out" / "p_qc_overlay.png").exists()
    assert res.detections.metadata["detector"]["detector"] == "otsu_nuclei"


def test_process_matches_separate_stages():
    # fused process() and the separate stages should find the same detections
    proc1, _ = _make_processor([(150, 150), (400, 300)], size=(600, 800))
    proc2, _ = _make_processor([(150, 150), (400, 300)], size=(600, 800))
    det_a = proc1.detect_cells(
        proc1.select_tiles(qc=[BrightnessQC(low=50, high=252)], tissue=None),
        OtsuNucleiDetector(min_area=120),
    )
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        res = proc2.process(
            OtsuNucleiDetector(min_area=120),
            output_dir=d,
            qc=[BrightnessQC(low=50, high=252)],
            tissue=None,
            crop_size=48,
        )
    assert len(det_a) == len(res.detections)


def test_entire_slide_flag():
    proc, _ = _make_processor([(150, 150)])
    # entire_slide keeps all grid tiles regardless of tissue
    sel = proc.select_tiles(entire_slide=True)
    grid_size = len(sel.accepted) + len(sel.rejected)
    assert len(sel.accepted) == grid_size


def test_custom_callable_detector_through_processor(tmp_path):
    proc, _ = _make_processor([(150, 150)])

    def one_per_tile(image):
        return [Detection(bbox=(0, 0, 20, 20), confidence=0.5)]

    dets = proc.detect_cells(proc.select_tiles(tissue=None), CallableDetector(one_per_tile))
    assert len(dets) == len(proc.select_tiles(tissue=None).accepted)


def test_save_detection_examples(tmp_path):
    import re as _re

    from PIL import Image

    centers = [(60, 60), (70, 65), (300, 300), (500, 400), (520, 420), (540, 440)]
    proc, _ = _make_processor(centers, size=(600, 800), tile=256, overlap=0)
    dets = proc.detect_cells(proc.select_tiles(tissue=None), OtsuNucleiDetector(min_area=80))
    assert len(dets) >= 3

    paths = proc.save_detection_examples(dets, tmp_path / "ex", n_per_group=2)
    assert len(paths) >= 1
    for p in paths:
        assert p.exists() and p.suffix == ".png"
        assert _re.match(r"(high|mid|low)_\d+_n\d+_x\d+_y\d+\.png$", p.name)
    # overlay is a valid tile-sized RGB image
    im = Image.open(paths[0])
    assert im.size == (256, 256)
    # the count encoded in a 'high_' filename is the max per-tile count
    highs = [p for p in paths if p.name.startswith("high_1_")]
    assert highs, "expected a high_1_ example"
    n_high = int(_re.search(r"_n(\d+)_", highs[0].name).group(1))
    assert n_high >= 1


def test_save_detection_examples_empty(tmp_path):
    proc, _ = _make_processor([(50, 50)])
    assert proc.save_detection_examples(Detections.empty(), tmp_path / "e") == []


def test_examples_include_tiles_without_detections(tmp_path):
    pytest.importorskip("cv2")
    from smear2cell import ArraySlideReader, ExecutionConfig, SlideProcessor, TilingConfig
    from smear2cell.detection import OtsuNucleiDetector

    centers = [(100 + 60 * i, 120 + 60 * j) for i in range(6) for j in range(10)]  # left side only
    img, _ = make_blob_image(size=(768, 1024), centers=centers, radius=12)
    with SlideProcessor(ArraySlideReader(img), tiling=TilingConfig(tile_size=256),
                        execution=ExecutionConfig(batch_size=4, num_workers=1)) as proc:
        res = proc.process(OtsuNucleiDetector(min_area=20), output_dir=tmp_path / "c",
                           tissue=None, crop_size=32)
        paths = proc.save_detection_examples(res.detections, tmp_path / "ex", n_per_group=2,
                                             tiles=res.selection.accepted)
    names = [p.name for p in paths]
    assert any(n.startswith("high_") for n in names)
    assert any(n.startswith("zero_") and "_n0_" in n for n in names)  # empty right-hand tiles
