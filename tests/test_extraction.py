import numpy as np
from PIL import Image

from smear2cell import ArraySlideReader
from smear2cell.config import CropConfig
from smear2cell.detections import Detections
from smear2cell.extraction import crop_region, extract_cells, resolve_crop_size, sample_indices
from smear2cell.geometry import SlideGeometry


def _reader_with_marker():
    img = np.full((200, 200, 3), 255, np.uint8)
    img[95:105, 95:105] = (255, 0, 0)  # red marker at centre (100, 100)
    return ArraySlideReader(img, slide_id="marker")


def _detections(centers, bboxes=None):
    centers = np.asarray(centers, float)
    if bboxes is None:
        bboxes = np.hstack([centers - 5, centers + 5])
    n = len(centers)
    return Detections(
        centers=centers,
        bboxes=bboxes,
        confidences=np.ones(n),
        class_ids=np.zeros(n, int),
        tile_xy=np.zeros((n, 2), int),
    )


def test_crop_region_centered_marker():
    reader = _reader_with_marker()
    crop = crop_region(reader, 100 - 24, 100 - 24, 48, 48, (255, 255, 255))
    assert crop.shape == (48, 48, 3)
    assert np.array_equal(crop[24, 24], [255, 0, 0])  # marker at crop centre


def test_edge_of_slide_crop_pads():
    reader = _reader_with_marker()
    # crop centred near the corner extends off-slide and must white-pad
    crop = crop_region(reader, -20, -20, 60, 60, (255, 255, 255))
    assert crop.shape == (60, 60, 3)
    assert np.array_equal(crop[0, 0], [255, 255, 255])  # padded corner


def test_resolve_crop_size_pixels_and_microns():
    g = SlideGeometry(level0_size=(100, 100), mpp_x=0.5, mpp_y=0.5)
    assert resolve_crop_size(CropConfig(crop_size=144), g) == 144
    assert resolve_crop_size(CropConfig(crop_size_um=20, crop_size=None), g) == 40


def test_extract_cells_writes_images_and_table(tmp_path):
    reader = _reader_with_marker()
    dets = _detections([[100, 100], [50, 50]])
    table = extract_cells(
        reader, dets, tmp_path / "cells", config=CropConfig(crop_size=48), slide_id="s"
    )
    assert len(table) == 2
    files = sorted((tmp_path / "cells").glob("*.png"))
    assert len(files) == 2
    # the (100,100) crop must contain the red marker at its centre
    img = np.asarray(Image.open(table.rows[0]["crop_path"]))
    assert np.array_equal(img[24, 24], [255, 0, 0])
    assert table.rows[0]["x"] == 100 and table.rows[0]["y"] == 100


def test_extract_cells_output_size_resizes(tmp_path):
    reader = _reader_with_marker()
    dets = _detections([[100, 100]])
    extract_cells(
        reader, dets, tmp_path / "c", config=CropConfig(crop_size=48, output_size=96), slide_id="s"
    )
    img = Image.open(sorted((tmp_path / "c").glob("*.png"))[0])
    assert img.size == (96, 96)


def test_extract_bbox_mode_with_context(tmp_path):
    reader = _reader_with_marker()
    dets = _detections([[100, 100]], bboxes=np.array([[90, 90, 110, 110]], float))
    config = CropConfig(crop_size=64, mode="bbox", context=0.5, output_size=48)
    table = extract_cells(reader, dets, tmp_path / "c", config=config, slide_id="s")
    assert len(table) == 1
    img = Image.open(table.rows[0]["crop_path"])
    assert img.size == (48, 48)


def test_extract_no_detections(tmp_path):
    reader = _reader_with_marker()
    empty = Detections.empty()
    table = extract_cells(reader, empty, tmp_path / "c", slide_id="s")
    assert len(table) == 0


def test_extract_subset_indices(tmp_path):
    reader = _reader_with_marker()
    dets = _detections([[10, 10], [50, 50], [100, 100]])
    table = extract_cells(
        reader, dets, tmp_path / "c", config=CropConfig(crop_size=32),
        indices=np.array([0, 2]), slide_id="s"
    )
    assert len(table) == 2
    assert {r["cell_id"] for r in table.rows} == {0, 2}


def test_sample_indices_caps():
    rng = np.random.default_rng(0)
    assert sample_indices(100, 0, 1.0, rng).size == 100  # no cap
    assert sample_indices(100, 10, 1.0, rng).size == 10
    assert sample_indices(100, 0, 0.25, rng).size == 25
    assert sample_indices(0, 10, 1.0, rng).size == 0
    # smaller cap wins
    assert sample_indices(100, 10, 0.5, rng).size == 10


def test_sample_indices_reproducible():
    a = sample_indices(1000, 50, 1.0, np.random.default_rng(42))
    b = sample_indices(1000, 50, 1.0, np.random.default_rng(42))
    assert np.array_equal(a, b)


def test_crop_config_size_defaults():
    import pytest

    from smear2cell.exceptions import ConfigurationError

    assert CropConfig().crop_size == 144
    um = CropConfig(crop_size_um=25, output_size=256)
    assert um.crop_size is None and um.crop_size_um == 25
    with pytest.raises(ConfigurationError):
        CropConfig(crop_size=144, crop_size_um=25)


def test_save_masks_writes_aligned_cell_masks(tmp_path):
    import numpy as np
    from PIL import Image

    from smear2cell import ArraySlideReader, Detections
    from smear2cell.extraction import extract_cells

    reader = ArraySlideReader(np.full((400, 400, 3), 220, np.uint8))
    square = np.array([[180, 180], [220, 180], [220, 220], [180, 220]], np.float32)  # 40x40 cell
    dets = Detections(
        centers=[[200, 200], [100, 100]], bboxes=[[180, 180, 220, 220], [90, 90, 110, 110]],
        confidences=[0.9, 0.8], class_ids=[0, 0], tile_xy=[[0, 0], [0, 0]],
        poly_coords=square, poly_offsets=[0, 4, 4],          # second cell has no polygon
    )
    cfg = CropConfig(crop_size=80, output_size=160, save_masks=True)
    table = extract_cells(reader, dets, tmp_path, config=cfg, slide_id="s")
    rows = {r["cell_id"]: r for r in table.rows}
    m = np.asarray(Image.open(rows[0]["mask_path"]))
    assert m.shape == (160, 160) and set(np.unique(m)) <= {0, 255}
    frac = (m > 0).mean()
    assert 0.2 < frac < 0.3                                   # 40x40 cell in an 80x80 window
    assert m[80, 80] == 255 and m[5, 5] == 0                  # centred
    assert rows[1]["mask_path"] == ""                         # no polygon -> no mask


def test_resolve_weights_picks_model(monkeypatch):
    import pytest

    from smear2cell.pipeline.weights import resolve_weights

    monkeypatch.setenv("SMEAR2CELL_SEG_WEIGHTS", "/models/seg.pt")
    monkeypatch.setenv("SMEAR2CELL_WEIGHTS", "/models/det.pt")
    assert resolve_weights(None, "seg") == "/models/seg.pt"
    assert resolve_weights(None) == "/models/det.pt"
    assert resolve_weights("/x.pt", "seg") == "/x.pt"
    with pytest.raises(SystemExit):
        resolve_weights(None, "nope")
