"""Structured metadata mapping every extracted crop back to its source cell.

:class:`CellTable` is a light, dependency-free row store with a fixed schema. It
writes to CSV (stdlib, always available), Parquet (via pandas + pyarrow), or HDF5
(via h5py) — chosen by file extension or an explicit ``format``. CSV streams row by
row, so writing scales to very large slides without holding a DataFrame in memory.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path

#: Canonical column order for a cell table.
COLUMNS: tuple[str, ...] = (
    "cell_id",
    "slide_id",
    "x",
    "y",
    "width",
    "height",
    "confidence",
    "class_id",
    "class",
    "detector",
    "tile_x",
    "tile_y",
    "crop_path",
    "mask_path",
)


class CellTable:
    """An ordered table of per-cell metadata rows."""

    def __init__(self, rows: Sequence[dict] | None = None, columns: Sequence[str] = COLUMNS):
        self.columns = tuple(columns)
        self.rows: list[dict] = list(rows or [])

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def append(self, row: dict) -> None:
        self.rows.append(row)

    def extend(self, rows: Iterable[dict]) -> None:
        self.rows.extend(rows)

    # -- IO -------------------------------------------------------------------
    def save(self, path: str | Path, format: str | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fmt = (format or path.suffix.lstrip(".") or "csv").lower()
        if fmt == "csv":
            self._to_csv(path)
        elif fmt in ("parquet", "pq"):
            self._to_parquet(path)
        elif fmt in ("h5", "hdf5"):
            self._to_hdf5(path)
        else:
            raise ValueError(f"unsupported cell-table format {fmt!r}; use csv/parquet/h5.")
        return path

    def _to_csv(self, path: Path) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            writer.writeheader()
            for row in self.rows:
                writer.writerow({k: row.get(k) for k in self.columns})

    def _to_parquet(self, path: Path) -> None:
        self.to_pandas().to_parquet(path, index=False)

    def _to_hdf5(self, path: Path) -> None:
        import h5py
        import numpy as np

        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(path, "w") as f:
            g = f.create_group("cells")
            for col in self.columns:
                values = [row.get(col) for row in self.rows]
                if col in ("cell_id", "class_id", "tile_x", "tile_y"):
                    data = np.array([0 if v is None else int(v) for v in values], dtype=np.int64)
                elif col in ("x", "y", "width", "height", "confidence"):
                    data = np.array(
                        [float("nan") if v is None else float(v) for v in values],
                        dtype=np.float64,
                    )
                else:
                    data = np.array(["" if v is None else str(v) for v in values], dtype=object)
                    g.create_dataset(col, data=data, dtype=str_dt, compression="gzip")
                    continue
                g.create_dataset(col, data=data, compression="gzip")

    def to_pandas(self):
        import pandas as pd

        return pd.DataFrame(self.rows, columns=list(self.columns))

    @classmethod
    def load(cls, path: str | Path) -> CellTable:
        path = Path(path)
        fmt = path.suffix.lstrip(".").lower()
        if fmt == "csv":
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            return cls(rows)
        if fmt in ("parquet", "pq"):
            import pandas as pd

            return cls(pd.read_parquet(path).to_dict("records"))
        if fmt in ("h5", "hdf5"):
            import h5py

            with h5py.File(path, "r") as f:
                g = f["cells"]
                cols = list(g.keys())
                n = len(g[cols[0]]) if cols else 0
                data = {c: g[c][:] for c in cols}
            rows = []
            for i in range(n):
                row = {}
                for c in cols:
                    v = data[c][i]
                    row[c] = v.decode() if isinstance(v, bytes) else v
                rows.append(row)
            return cls(rows)
        raise ValueError(f"unsupported cell-table format {fmt!r}.")

    def __repr__(self) -> str:
        return f"CellTable(n={len(self)})"
