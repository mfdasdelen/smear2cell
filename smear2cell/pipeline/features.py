"""Cell feature extraction: encode each per-cell crop into an embedding vector.

Runs after the crops are produced. Given a :class:`~smear2cell.celltable.CellTable`
(the ``cells`` of a pipeline result) and a :class:`BaseCellEncoder`, it loads each
crop, encodes it in batches, and writes one self-contained ``.h5`` per slide into a
``features/`` directory under the output root.

The ``.h5`` layout mirrors TRIDENT's feature files (``features`` alongside ``coords``),
so it is self-describing for downstream work:

    features/<slide>.h5
        features    (n, dim) float32    — one embedding per cell
        coords      (n, 2)   int32      — cell centre (x, y) in level-0 pixels
        cell_ids    (n,)     int32
        confidence  (n,)     float32
        class_id    (n,)     int32
        crop_paths  (n,)     str
        attrs: encoder, embed_dim, slide_id, n_cells
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..logging_utils import get_logger

log = get_logger("smear2cell.pipeline")


def _load_one(row, transform):
    """Open a crop and apply the encoder transform; None on any failure."""
    path = row.get("crop_path")
    if not path or not Path(path).exists():
        return None
    try:
        from PIL import Image

        with Image.open(path) as im:
            tensor = transform(im.convert("RGB"))
        return tensor, row
    except Exception as exc:  # noqa: BLE001 - a bad crop must not abort the slide
        log.debug("skip crop %s: %s", path, exc)
        return None


def extract_slide_features(
    cells,
    encoder,
    out_h5: Path,
    *,
    device: str = "cpu",
    batch_size: int = 64,
    num_workers: int = 4,
    slide_id: str = "",
) -> int:
    """Encode every crop in ``cells`` and write ``out_h5``. Returns the cell count.

    ``encoder`` is a built :class:`BaseCellEncoder` (already on ``device`` and in eval
    mode). Crops are read from each row's ``crop_path``.
    """
    import h5py
    import torch

    rows = [r for r in cells.rows if r.get("crop_path")]
    out_h5 = Path(out_h5)
    out_h5.parent.mkdir(parents=True, exist_ok=True)

    transform = encoder.eval_transforms
    use_cuda = str(device).startswith("cuda")

    feats: list[np.ndarray] = []
    kept: list[dict] = []
    pool = ThreadPoolExecutor(max_workers=max(1, num_workers))
    try:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            loaded = [r for r in pool.map(lambda x: _load_one(x, transform), chunk) if r]
            if not loaded:
                continue
            batch = torch.stack([t for t, _ in loaded]).to(device, non_blocking=True)
            with torch.inference_mode():
                if use_cuda:
                    with torch.autocast(device_type="cuda", dtype=encoder.precision):
                        z = encoder(batch)
                else:
                    z = encoder(batch)
            z = z.float().cpu().numpy()
            if z.ndim > 2:  # (B, tokens, dim) -> take the CLS/first token
                z = z[:, 0, :]
            feats.append(z)
            kept.extend(r for _, r in loaded)
    finally:
        pool.shutdown(wait=True)

    if feats:
        features = np.concatenate(feats, axis=0).astype("float32")
    else:
        dim = getattr(encoder, "embed_dim", 0) or 0
        features = np.zeros((0, dim), dtype="float32")

    n = features.shape[0]
    # Rows may come from a live CellTable (numbers) or a reloaded CSV (strings).
    def num(r, key, default=0.0):
        v = r.get(key)
        return float(v) if v not in (None, "") else default

    coords = np.array(
        [[round(num(r, "x")), round(num(r, "y"))] for r in kept], dtype="int32"
    ).reshape(n, 2)
    cell_ids = np.array([int(num(r, "cell_id")) for r in kept], dtype="int32")
    confidence = np.array([num(r, "confidence") for r in kept], dtype="float32")
    class_id = np.array([int(num(r, "class_id")) for r in kept], dtype="int32")
    crop_paths = [str(r.get("crop_path") or "") for r in kept]

    with h5py.File(out_h5, "w") as h:
        h.create_dataset("features", data=features, compression="gzip")
        h.create_dataset("coords", data=coords)
        h.create_dataset("cell_ids", data=cell_ids)
        h.create_dataset("confidence", data=confidence)
        h.create_dataset("class_id", data=class_id)
        h.create_dataset("crop_paths", data=np.array(crop_paths, dtype=object),
                         dtype=h5py.string_dtype())
        h.attrs["encoder"] = getattr(encoder, "enc_name", "") or ""
        h.attrs["embed_dim"] = int(features.shape[1]) if features.ndim == 2 else 0
        h.attrs["slide_id"] = slide_id
        h.attrs["n_cells"] = int(n)

    log.info("features: wrote %d x %s embeddings -> %s",
             n, features.shape[1] if features.ndim == 2 else "?", out_h5)
    return n
