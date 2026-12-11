import pytest

from smear2cell.celltable import COLUMNS, CellTable


def _rows():
    return [
        {"cell_id": 0, "slide_id": "s", "x": 1.0, "y": 2.0, "width": 10.0, "height": 10.0,
         "confidence": 0.9, "class_id": 0, "class": "wbc", "detector": "yolo",
         "tile_x": 0, "tile_y": 0, "crop_path": "/tmp/a.png"},
        {"cell_id": 1, "slide_id": "s", "x": 3.0, "y": 4.0, "width": 12.0, "height": 12.0,
         "confidence": 0.5, "class_id": 1, "class": "rbc", "detector": "yolo",
         "tile_x": 0, "tile_y": 0, "crop_path": "/tmp/b.png"},
    ]


def test_csv_roundtrip(tmp_path):
    table = CellTable(_rows())
    path = table.save(tmp_path / "cells.csv")
    loaded = CellTable.load(path)
    assert len(loaded) == 2
    assert loaded.rows[0]["class"] == "wbc"
    # CSV round-trips as strings
    assert loaded.rows[1]["class_id"] == "1"


def test_hdf5_roundtrip(tmp_path):
    table = CellTable(_rows())
    path = table.save(tmp_path / "cells.h5")
    loaded = CellTable.load(path)
    assert len(loaded) == 2
    assert loaded.rows[0]["class"] == "wbc"
    assert int(loaded.rows[1]["class_id"]) == 1


def test_columns_and_header_order(tmp_path):
    table = CellTable(_rows())
    path = table.save(tmp_path / "cells.csv")
    header = path.read_text().splitlines()[0]
    assert header == ",".join(COLUMNS)


def test_empty_table(tmp_path):
    table = CellTable([])
    path = table.save(tmp_path / "empty.csv")
    assert CellTable.load(path).rows == []


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError):
        CellTable(_rows()).save(tmp_path / "x.txt", format="txt")
