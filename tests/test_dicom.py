"""DICOM series handling: one folder of .dcm files == one slide.

Uses fake .dcm files (empty/size-only) and a stubbed OpenSlide reader, so these run
without a DICOM backend — they check the *grouping/representative* logic, which is
where the "each file treated as a separate slide" bug lived.
"""

from pathlib import Path

import numpy as np

from smear2cell.io import factory
from smear2cell.io.array_reader import ArraySlideReader


def _make_series(folder: Path, sizes: dict[str, int]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, nbytes in sizes.items():
        (folder / name).write_bytes(b"\0" * nbytes)


def test_is_dicom_predicate(tmp_path):
    series = tmp_path / "PBS-Edge-to-Edge"
    _make_series(series, {"SM0000.dcm": 10, "label.dcm": 2})
    assert factory._is_dicom(series) is True
    assert factory._is_dicom(series / "SM0000.dcm") is True
    assert factory._is_dicom(tmp_path / "x.png") is False


def test_open_dicom_dir_picks_largest_and_names_by_folder(tmp_path, monkeypatch):
    series = tmp_path / "PBS-Edge-to-Edge"
    # SM0000 is the largest (level 0); others are smaller pyramid levels + ancillary
    _make_series(series, {"SM0000.dcm": 900, "SM0001.dcm": 200, "SM0008.dcm": 5,
                          "label.dcm": 3, "thumbnail.dcm": 2})

    opened = {}

    class FakeOSR(ArraySlideReader):
        def __init__(self, path):
            opened["path"] = Path(path)
            super().__init__(np.zeros((8, 8, 3), np.uint8), slide_id=Path(path).stem)

    monkeypatch.setattr("smear2cell.io.openslide_reader.OpenSlideReader", FakeOSR)

    reader = factory.open_slide(series)
    # OpenSlide is handed ONE representative (the largest = level-0), not every file
    assert opened["path"].name == "SM0000.dcm"
    # the slide is named after the series folder, not the per-file name
    assert reader.slide_id == "PBS-Edge-to-Edge"


def test_open_single_dcm_names_by_parent(tmp_path, monkeypatch):
    series = tmp_path / "case_A"
    _make_series(series, {"SM0000.dcm": 100})

    class FakeOSR(ArraySlideReader):
        def __init__(self, path):
            super().__init__(np.zeros((8, 8, 3), np.uint8), slide_id=Path(path).stem)

    monkeypatch.setattr("smear2cell.io.openslide_reader.OpenSlideReader", FakeOSR)
    reader = factory.open_slide(series / "SM0000.dcm")
    assert reader.slide_id == "case_A"  # series folder, not "SM0000"


def test_cli_discovery_collapses_dicom_series(tmp_path):
    from smear2cell.cli import _iter_slides

    data = tmp_path / "data"
    _make_series(data / "slideA", {"SM0000.dcm": 10, "SM0001.dcm": 5, "label.dcm": 1})
    _make_series(data / "slideB", {"SM0000.dcm": 8})
    (data / "other.svs").write_bytes(b"\0")  # a normal slide file alongside

    found = _iter_slides(data, ext=None, recursive=True)
    names = sorted(p.name for p in found)
    # each DICOM series collapses to its folder; no individual .dcm files leak through
    assert "slideA" in names and "slideB" in names
    assert not any(p.suffix == ".dcm" for p in found)
    assert (data / "other.svs") in found
    # exactly 3 units: two series folders + one .svs
    assert len(found) == 3


def test_cli_discovery_single_series_folder(tmp_path):
    from smear2cell.cli import _iter_slides

    series = tmp_path / "PBS-Full-Field"
    _make_series(series, {"SM0000.dcm": 10, "SM0001.dcm": 5, "SM0002.dcm": 2})
    found = _iter_slides(series, ext=".dcm", recursive=True)
    assert found == [series]  # one slide, not three files
