#!/usr/bin/env python
"""Batch end-to-end smear WSI processing, built on the ``smear2cell`` package.

Point it at a single slide or a directory of slides; it discovers every whole-slide
image, runs the full smear2cell pipeline on each (tile → quality control → cell
detection → deduplication → single-cell cropping), and writes structured outputs:

    <out>/
      thumbnails/<slide>.png              slide overview
      overlays/<slide>_qc.png             per-tile QC decision (accepted=blue, rejected=red)
      detections/<slide>.h5               all detections in global slide coordinates
      crops/<slide>/<slide>_cellNNNNNN_x<X>_y<Y>.png
      crops/<slide>/<slide>_cells.csv     one row per cropped cell (coords + crop path)
      summary.csv                         one row per slide (counts, timing, status)
      run_config.json                     the exact configuration used

Inputs mirror the reference ``03_process_wsi_scopio.sh``: ``--input`` is a file or a
directory, ``--ext`` selects the slide extension, and ``--recursive`` walks Scopio
Deep Zoom trees (each ``<slide>.dzi`` in its own subfolder).

``--config`` supplies defaults (any command-line flag overrides it): a bundled preset
(``blood`` [default], ``bone_marrow``, ``bone_marrow_particles``, ``cytospin``) or a path to
your own YAML. ``--roi`` picks where on the smear to read: ``clinical`` (default; best fields
until 500 blood / 2000 marrow cells), ``research`` (best 20% of the smear) or ``all``.

Install with the pipeline extra (``pip install 'smear2cell[pipeline]'``). The YOLO cell
detector defaults to a checkpoint published on HuggingFace, downloaded + cached on first
use; override it with ``--weights /path/to/best.pt`` or the ``SMEAR2CELL_WEIGHTS`` env var.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import smear2cell
from smear2cell import CropConfig, ExecutionConfig, SlideProcessor, TilingConfig
from smear2cell.io import slide_name
from smear2cell.logging_utils import configure_logging, get_logger
from smear2cell.visualization import save_image

log = get_logger("smear2cell.pipeline")

_CONFIGS = Path(__file__).resolve().parent / "configs"
DEFAULT_CONFIG = "blood"


def _resolve_config(cfg):
    """Resolve --config to a file: None->bundled default; a path->itself; a bare preset
    name->bundled configs/<name>.yaml."""
    if cfg is None:
        return _CONFIGS / f"{DEFAULT_CONFIG}.yaml"
    cfg = Path(cfg)
    if cfg.exists():
        return cfg
    for cand in (_CONFIGS / cfg.name, _CONFIGS / f"{cfg.name}.yaml"):
        if cand.exists():
            return cand
    presets = sorted(p.stem for p in _CONFIGS.glob("*.yaml"))
    raise SystemExit(f"config not found: {cfg}. Bundled presets: {presets}")

# Whole-slide formats searched when --input is a directory and --ext is unset. Plain
# raster images (.png/.jpg/...) are deliberately excluded: a folder of slides often also
# holds thumbnails, label images or earlier outputs, which must not be processed as
# slides. Use --ext .png (or pass a single image as --input) to process plain images.
DEFAULT_EXTS = (
    ".svs", ".tiff", ".tif", ".mrxs", ".ndpi", ".zif", ".bif", ".scn", ".dzi", ".dcm", ".czi",
)

SUMMARY_COLUMNS = (
    "slide_id",
    "status",
    "n_tiles_total",
    "n_tiles_accepted",
    "n_detections",
    "n_unique_cells",
    "n_crops",
    "n_features",
    "seconds",
    "error",
)


# --------------------------------------------------------------------------- #
# Slide discovery
# --------------------------------------------------------------------------- #
def discover_slides(
    inp: Path, ext: str | None, recursive: bool, exclude: Path | None = None
) -> list[Path]:
    """Return the list of slides under ``inp`` (a single file or a directory).

    DICOM whole-slide images are a *series* of ``.dcm`` files in one folder (full
    resolution + pyramid levels + label/overview/thumbnail), all representing ONE
    slide. They are collapsed to a single unit per folder (the folder path), so the
    pipeline processes each series once instead of once per file.

    Anything under ``exclude`` (the output directory, when it sits inside ``inp``) is
    ignored so a re-run never treats its own outputs as slides.
    """
    if inp.is_file() or inp.suffix.lower() == ".dzi":
        return [inp]
    if not inp.is_dir():
        raise SystemExit(f"--input not found: {inp}")
    exts = {ext.lower()} if ext else set(DEFAULT_EXTS)
    walker = list(inp.rglob("*") if recursive else inp.iterdir())
    matched = [p for p in walker if p.suffix.lower() in exts]
    if exclude is not None:
        skip = exclude.resolve()
        matched = [p for p in matched if not p.resolve().is_relative_to(skip)]

    # Collapse each DICOM series (folder of .dcm files) into one slide unit.
    dcm_dirs = sorted({p.parent for p in matched if p.suffix.lower() == ".dcm"})
    others = sorted(p for p in matched if p.suffix.lower() != ".dcm")
    return others + dcm_dirs


# --------------------------------------------------------------------------- #
# Pipeline component construction from parsed args
# --------------------------------------------------------------------------- #
def build_qc(args) -> list:
    """Assemble the QC checks (cheap first so short-circuiting skips costly ones)."""
    from smear2cell.qc import BlurQC, BrightnessQC, SaturationQC

    # Peripheral-blood presets tuned on the MLL quality dataset take over QC entirely.
    if args.qc_preset == "blood-model":
        from smear2cell.qc import BloodTileQC

        return [BloodTileQC(threshold=args.blood_qc_thresh)]
    if args.qc_preset == "blood-rule":
        from smear2cell.qc import peripheral_blood_qc

        return peripheral_blood_qc()

    qc = []
    if args.brightness and getattr(args, "roi", "all") != "all":
        # The ROI score already chooses the region relative to each slide; a fixed brightness
        # band would discard the whole readable region on dark scans.
        log.info("--roi: absolute brightness band skipped (ROI selection is slide-relative)")
    elif args.brightness:
        qc.append(BrightnessQC(low=args.dark_thresh, high=args.bright_thresh))
    if args.saturation:
        qc.append(SaturationQC(min_saturation=args.min_saturation))
    if args.blur:
        qc.append(BlurQC(min_variance=args.blur_min_variance))
    if args.qc_model:
        from smear2cell.qc import ModelQC

        qc.append(ModelQC(args.qc_model, threshold=args.qc_thresh, device=args.device))
    return qc


def build_detector(args):
    """Construct the detector: trained YOLO (needs --weights) or the classical Otsu one."""
    if args.detector == "yolo":
        from smear2cell.detection import YOLODetector

        from .weights import resolve_weights

        weights = resolve_weights(args.weights, args.model)  # explicit path, env, or HF default
        return YOLODetector(
            weights, conf=args.conf, iou=args.iou, imgsz=args.tile, device=args.device
        )
    if args.detector == "otsu":
        from smear2cell.detection import OtsuNucleiDetector

        return OtsuNucleiDetector(min_area=args.min_area)
    raise SystemExit(f"unknown detector {args.detector!r}")


def build_roi(args):
    """The smear ROI selector for --roi research|clinical, or None (--roi all)."""
    if getattr(args, "roi", "all") == "all":
        return None
    from smear2cell.roi import SmearROISelector

    return SmearROISelector(
        mode=args.roi, specimen=args.specimen, particles=args.particles,
        keep_fraction=args.roi_keep, target_cells=args.target_cells, blur_rel=args.blur_rel,
        num_workers=args.workers,
    )


def build_cell_encoder(args):
    """Build the cell feature encoder once (loaded on device, eval mode), or None."""
    if not getattr(args, "extract_features", False):
        return None
    from .encoders import cell_encoder_factory

    log.info("loading cell encoder %r ...", args.cell_encoder)
    encoder = cell_encoder_factory(args.cell_encoder, weights_path=args.cell_encoder_weights)
    encoder.to(args.device).eval()
    log.info("cell encoder %s ready (dim=%s) on %s",
             getattr(encoder, "enc_name", args.cell_encoder),
             getattr(encoder, "embed_dim", "?"), args.device)
    return encoder


def build_configs(args) -> tuple[TilingConfig, ExecutionConfig, CropConfig]:
    tiling = TilingConfig(
        tile_size=args.tile,
        overlap=args.overlap,
        level=args.level,
        magnification=args.mag,
        qc_level=args.qc_level,
        qc_magnification=args.qc_mag,
    )
    execution = ExecutionConfig(
        batch_size=args.batch, num_workers=args.workers, device=args.device
    )
    crop = CropConfig(
        crop_size=None if args.crop_um else args.crop,
        crop_size_um=args.crop_um,
        output_size=args.output_size,
        image_format=args.image_format,
        save_masks=args.save_masks,
    )
    return tiling, execution, crop


# --------------------------------------------------------------------------- #
# Per-slide processing
# --------------------------------------------------------------------------- #
def _load_existing_cells(cells_csv: Path, crops_dir: Path):
    """Reload a slide's cell table, re-pointing crop paths at ``crops_dir`` if needed."""
    from smear2cell import CellTable

    cells = CellTable.load(cells_csv)
    for cell in cells.rows:
        path = cell.get("crop_path")
        if path and not Path(path).exists():  # e.g. written relative to another cwd
            cell["crop_path"] = str(crops_dir / Path(path).name)
    return cells


def process_one_slide(slide_path: Path, out: Path, detector, qc, tissue, configs, args,
                      encoder=None, roi=None) -> dict:
    """Run the full pipeline on one slide; return a summary row (never raises).

    With ``--skip-existing`` a slide counts as done once its cell table exists — it is
    written last, whereas a detections ``.h5`` alone can be left by an interrupted run.
    When feature extraction is requested and only the feature file is missing, the
    existing crops are encoded instead of the slide being skipped.
    """
    tiling, execution, crop = configs
    slide_id = slide_name(slide_path)
    row = {c: "" for c in SUMMARY_COLUMNS}
    row["slide_id"] = slide_id

    dirs = {
        "thumbnails": out / "thumbnails",
        "overlays": out / "overlays",
        "detections": out / "detections",
        "crops": out / "crops" / slide_id,
    }
    if args.save_examples:
        dirs["examples"] = out / "examples" / slide_id
    det_h5 = dirs["detections"] / f"{slide_id}.h5"
    cells_csv = dirs["crops"] / f"{slide_id}_cells.csv"
    feat_h5 = out / "features" / f"{slide_id}.h5"

    crops_done = args.skip_existing and det_h5.exists() and cells_csv.exists()
    if crops_done and (encoder is None or feat_h5.exists()):
        log.info("[skip] %s (already processed)", slide_id)
        row["status"] = "skipped"
        return row

    t0 = time.time()
    try:
        if crops_done:
            # Crops exist but features don't (e.g. --extract-features added on a re-run).
            log.info("[%s] crops already exist; extracting features only", slide_id)
            cells = _load_existing_cells(cells_csv, dirs["crops"])
            row.update(status="features_only", n_unique_cells=len(cells), n_crops=len(cells))
        else:
            for d in dirs.values():
                d.mkdir(parents=True, exist_ok=True)

            with SlideProcessor(
                slide_path, tiling=tiling, execution=execution, slide_id=slide_id
            ) as proc:
                g = proc.geometry
                log.info(
                    "[%s] %dx%d  levels=%d  mpp=%s  mag=%s",
                    slide_id, g.width, g.height, g.level_count, g.mpp, g.objective_power,
                )

                # A micron crop size needs the slide's mpp; fall back to pixels when
                # absent so a slide without resolution metadata is still cropped.
                slide_crop = crop
                if crop.crop_size_um is not None and not g.mpp:
                    slide_crop = replace(crop, crop_size=args.crop, crop_size_um=None)
                    log.warning(
                        "[%s] no mpp metadata; cropping %dx%d px instead of %g um.",
                        slide_id, args.crop, args.crop, crop.crop_size_um,
                    )

                # Thumbnail (cached, so process() below reuses it — no extra slide read).
                thumb = proc.get_thumbnail(args.thumb_size)
                save_image(thumb.image, dirs["thumbnails"] / f"{slide_id}.png")

                result = proc.process(
                    detector,
                    output_dir=dirs["crops"],
                    qc=qc,
                    tissue=tissue,
                    tissue_min_fraction=args.tissue_min_fraction,
                    thumb_size=args.thumb_size,
                    crop=slide_crop,
                    deduplicate=True,
                    iou_thresh=args.dedup_iou,
                    deepest_tile=args.deepest_tile,
                    max_cells=args.max_cells,
                    ratio=args.ratio,
                    seed=args.seed,
                    save_detections=det_h5,
                    save_overlay=dirs["overlays"] / f"{slide_id}_qc.png",
                    roi=roi,
                )
                if result.roi is not None:
                    save_image(result.roi.overlay(thumb, result.selection.accepted),
                               dirs["overlays"] / f"{slide_id}_roi.png")

                # Detection check: tiles with the most / median / fewest detections, plus
                # processed tiles with none, boxes drawn (shows cells the model misses).
                if args.save_examples:
                    proc.save_detection_examples(
                        result.detections, dirs["examples"], n_per_group=args.n_examples,
                        tiles=result.selection.accepted,
                    )

            cells = result.cells
            row.update(
                status="ok",
                n_tiles_total=result.selection.n_total,
                n_tiles_accepted=len(result.selection),
                n_detections=len(result.detections),
                n_unique_cells=len(cells),
                n_crops=len(cells),
            )

        # Optional last step: encode each cell crop into a per-slide feature .h5.
        if encoder is not None:
            from .features import extract_slide_features

            row["n_features"] = extract_slide_features(
                cells, encoder, feat_h5,
                device=args.device, batch_size=args.feat_batch_size,
                num_workers=args.workers, slide_id=slide_id,
            )

        row["seconds"] = round(time.time() - t0, 1)
        shown = {k: ("-" if v == "" else v) for k, v in row.items()}
        log.info(
            "[done] %s  %s  tiles %s/%s  detections %s  cells %s  features %s  (%.1fs)",
            slide_id, row["status"], shown["n_tiles_accepted"], shown["n_tiles_total"],
            shown["n_detections"], shown["n_crops"], shown["n_features"], row["seconds"],
        )
    except Exception as exc:  # noqa: BLE001 - one bad slide must not stop the batch
        row.update(status="failed", seconds=round(time.time() - t0, 1), error=str(exc))
        log.error("[FAILED] %s: %s", slide_id, exc)
        log.debug("%s", traceback.format_exc())
    return row


# --------------------------------------------------------------------------- #
# Argument parsing (+ optional YAML config as defaults)
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--config",
        type=Path,
        help="YAML defaults: a bundled preset (blood [default], bone_marrow, "
        "bone_marrow_particles, cytospin) or a path. "
        "CLI flags override it.",
    )

    io = p.add_argument_group("input / output")
    io.add_argument("--input", help="a slide file or a directory of slides")
    io.add_argument("--slide-list", type=Path, default=None,
                    help="text file of explicit slide paths (one per line; a file or a DICOM "
                         "series folder). Overrides --input; skips discovery. Useful for a "
                         "curated cohort scattered across a tree.")
    io.add_argument("--out-dir", required=True)
    io.add_argument("--ext", default=None, help="slide extension when --input is a dir (e.g. .dzi)")
    io.add_argument("--recursive", action="store_true", help="recurse (needed for Scopio DZI trees)")
    io.add_argument("--skip-existing", action="store_true",
                    help="skip slides already processed (cell table present); with "
                         "--extract-features, slides missing only their features file "
                         "get just that step")
    io.add_argument("--limit", type=int, default=0, help="process only the first N slides (0=all)")
    io.add_argument("--num-shards", type=int, default=1,
                    help="split the discovered slides into this many shards (for SLURM array jobs)")
    io.add_argument("--shard-index", type=int, default=0,
                    help="which shard (0..num-shards-1) this run processes; slides[idx::num-shards]")
    io.add_argument("--run-tag", default=None,
                    help="tag inserted into summary_/run_config_ filenames so multiple cohorts "
                         "sharing one --out-dir don't clobber each other's summaries")
    io.add_argument("--save-examples", action=argparse.BooleanOptionalAction, default=True,
                    help="save example tiles with detections drawn to <out>/examples/<slide>/: "
                         "most, median and fewest detections, plus processed tiles with none "
                         "(default on; --no-save-examples to skip)")
    io.add_argument("--n-examples", type=int, default=3,
                    help="number of example tiles per group (high/mid/low/zero)")

    tg = p.add_argument_group("tiling")
    tg.add_argument("--tile", type=int, default=512)
    tg.add_argument("--overlap", type=int, default=64)
    tg.add_argument("--level", type=int, default=None)
    tg.add_argument("--mag", type=float, default=None, help="detection target magnification")
    tg.add_argument("--qc-level", type=int, default=None,
                    help="run QC at this pyramid level (coarser than detection = faster I/O)")
    tg.add_argument("--qc-mag", type=float, default=None,
                    help="run QC at this magnification (default: same as detection)")
    tg.add_argument("--thumb-size", type=int, default=2048)

    qc = p.add_argument_group("quality control")
    qc.add_argument("--qc-preset", choices=["none", "blood-rule", "blood-model"], default="none",
                    help="peripheral-blood QC tuned on the MLL quality dataset: 'blood-rule' = "
                         "brightness/edge-density/focus band rule (~0.81 bal-acc); 'blood-model' = "
                         "compact 4-feature logistic QC (~0.85 bal-acc). Overrides the flags below.")
    qc.add_argument("--blood-qc-thresh", type=float, default=0.5,
                    help="BloodTileQC keep-probability threshold (higher = stricter)")
    qc.add_argument("--tissue", dest="tissue", action="store_true", default=True,
                    help="enable tissue detection pre-filter (default on)")
    qc.add_argument("--no-tissue", dest="tissue", action="store_false")
    qc.add_argument("--tissue-min-fraction", type=float, default=0.05)
    qc.add_argument("--brightness", dest="brightness", action="store_true", default=True,
                    help="enable mean-brightness prefilter (default on)")
    qc.add_argument("--no-brightness", dest="brightness", action="store_false")
    qc.add_argument("--dark-thresh", type=float, default=120.0)
    qc.add_argument("--bright-thresh", type=float, default=245.0)
    qc.add_argument("--saturation", action="store_true", help="require minimum staining saturation")
    qc.add_argument("--min-saturation", type=float, default=0.05)
    qc.add_argument("--blur", action="store_true", help="reject out-of-focus tiles")
    qc.add_argument("--blur-min-variance", type=float, default=100.0)
    qc.add_argument("--qc-model", default=None, help="path to a Torch tile-QC checkpoint")
    qc.add_argument("--qc-thresh", type=float, default=0.5)

    ro = p.add_argument_group("region of interest (where on the smear to read)")
    ro.add_argument("--roi", choices=["clinical", "research", "all", "off"], default="clinical",
                    help="clinical (default): best fields first until --target-cells cells; "
                         "research: the best --roi-keep fraction of the smear; all (alias off): "
                         "the whole smear, tile QC only")
    ro.add_argument("--specimen", choices=["bm", "pb"], default="bm",
                    help="bone-marrow aspirate (bm) or peripheral blood (pb): selects the "
                         "fitted ROI score and the clinical cell target (2000 / 500)")
    ro.add_argument("--particles", action=argparse.BooleanOptionalAction, default=False,
                    help="bm aspirates with particles (spicules): read the rim and trail around "
                         "detected marrow particles instead of the thin band; slides with "
                         "< 0.3 mm2 of particles fall back to the standard score")
    ro.add_argument("--roi-keep", type=float, default=0.20,
                    help="research mode: fraction of smear tiles kept (default 0.20)")
    ro.add_argument("--target-cells", type=int, default=None,
                    help="clinical mode: cells to collect (default 2000 bm / 500 pb)")
    ro.add_argument("--blur-rel", type=float, default=0.3,
                    help="with --roi: drop tiles sharper than less than this fraction of the "
                         "median tile sharpness (0 disables)")

    dt = p.add_argument_group("detection")
    dt.add_argument("--detector", choices=["yolo", "otsu"], default="yolo")
    dt.add_argument("--model", choices=["det", "seg"], default="det",
                    help="default YOLO model: det = cell detector (boxes), seg = cell "
                         "segmentation model (boxes + whole-cell masks)")
    dt.add_argument(
        "--weights",
        default=None,
        help="YOLO detector weights (.pt). Default: HuggingFace checkpoint, cached on first use.",
    )
    dt.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    dt.add_argument("--iou", type=float, default=0.5, help="in-tile NMS IoU")
    dt.add_argument("--min-area", type=int, default=80, help="otsu detector min blob area")

    ex = p.add_argument_group("dedup / extraction")
    ex.add_argument("--dedup-iou", type=float, default=0.75, help="global dedup IoU threshold")
    ex.add_argument("--deepest-tile", action=argparse.BooleanOptionalAction, default=False,
                    help="before NMS, drop the cut copies of a cell made by overlapping tiles, "
                         "keeping the copy from the tile that sees it whole; needs --overlap "
                         "at least the cell size (never compares neighbouring cells)")
    ex.add_argument("--crop", type=int, default=144, help="crop side in px")
    ex.add_argument("--crop-um", type=float, default=None, help="crop side in microns (needs mpp)")
    ex.add_argument("--output-size", type=int, default=None, help="resize each crop to this square")
    ex.add_argument("--save-masks", action=argparse.BooleanOptionalAction, default=False,
                    help="also write <crop>_mask.png per cell (off by default: a cell larger "
                         "than its crop gets a clipped mask; the full masks are always in the "
                         "detections .h5 with --model seg)")
    ex.add_argument("--image-format", default="png", choices=["png", "jpg", "webp"])
    ex.add_argument("--max-cells", type=int, default=0, help="subsample at most N cells/slide (0=all)")
    ex.add_argument("--ratio", type=float, default=1.0, help="subsample this fraction of cells")
    ex.add_argument("--seed", type=int, default=0)

    ft = p.add_argument_group("feature extraction")
    ft.add_argument("--extract-features", "--extract_features", dest="extract_features",
                    action="store_true",
                    help="after cropping, encode each cell crop and write one "
                         "features/<slide>.h5 per slide")
    ft.add_argument("--cell-encoder", "--cell_encoder", dest="cell_encoder", default="superbloom",
                    help="cell feature encoder (default: superbloom). See the encoder registry.")
    ft.add_argument("--cell-encoder-weights", "--cell_encoder_weights",
                    dest="cell_encoder_weights", default=None,
                    help="explicit encoder checkpoint path (else env / HuggingFace default)")
    ft.add_argument("--feat-batch-size", "--feat_batch_size", dest="feat_batch_size",
                    type=int, default=64, help="crops per encoder forward batch")

    rt = p.add_argument_group("runtime")
    rt.add_argument("--device", default="auto",
                    help='compute device: "auto" (GPU if available), "cuda:0", "0", or "cpu"')
    rt.add_argument("--batch", type=int, default=32)
    rt.add_argument("--workers", type=int, default=8)
    rt.add_argument("--log-level", default="INFO")
    return p


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    # First pass: pick up --config so its values can seed argparse defaults.
    # allow_abbrev=False so e.g. "--conf 0.25" is not mistaken for "--config".
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--config", type=Path)
    config_path = _resolve_config(pre.parse_known_args(argv)[0].config)
    if config_path:
        import yaml

        with open(config_path) as f:
            defaults = yaml.safe_load(f) or {}
        # normalise YAML keys (dashes -> underscores) to match argparse dest names
        defaults = {k.replace("-", "_"): v for k, v in defaults.items()}
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    # "off" is an alias of "all"; YAML 1.1 also reads a bare `roi: off` as False.
    if args.roi in ("off", False, None):
        args.roi = "all"
    return args


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)

    # Resolve the compute device up front (auto-detect GPU) and report it, so a
    # misconfigured CPU run on a GPU node is obvious immediately.
    args.device = smear2cell.resolve_device(args.device)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.slide_list:
        slides = [Path(ln.strip()) for ln in args.slide_list.read_text().splitlines() if ln.strip()]
        log.info("loaded %d slide path(s) from %s", len(slides), args.slide_list)
    elif args.input:
        slides = discover_slides(Path(args.input), args.ext, args.recursive, exclude=out)
    else:
        raise SystemExit("provide --input or --slide-list")
    if args.limit:
        slides = slides[: args.limit]
    n_total = len(slides)

    # Shard for SLURM array jobs: each task takes a strided slice of the sorted
    # slide list (slides[i::K]), so the work is balanced even when slides differ
    # in size, and every slide is covered exactly once across the K tasks.
    # --run-tag keeps the summary/run_config filenames of concurrent cohorts that
    # share one out-dir from colliding (per-slide artifacts are keyed by slide id).
    suffix = f"_{args.run_tag}" if args.run_tag else ""
    if args.num_shards > 1:
        if not 0 <= args.shard_index < args.num_shards:
            log.error("shard-index %d out of range for num-shards %d",
                      args.shard_index, args.num_shards)
            return 1
        slides = slides[args.shard_index :: args.num_shards]
        suffix = f"{suffix}_shard{args.shard_index:02d}"
        log.info("shard %d/%d: %d of %d slide(s)",
                 args.shard_index, args.num_shards, len(slides), n_total)

    if not slides:
        log.error("no slides found under %s", args.input)
        return 1
    log.info("found %d slide(s); smear2cell v%s", len(slides), smear2cell.__version__)

    # Build reusable components once (detector/model load once, reused across slides).
    qc = build_qc(args)
    detector = build_detector(args)
    tissue = "auto" if args.tissue else None
    configs = build_configs(args)
    encoder = build_cell_encoder(args)
    roi = build_roi(args)

    # Persist the exact run configuration for reproducibility. Sharded runs get a
    # per-shard filename so concurrent array tasks sharing one out-dir don't clobber.
    (out / f"run_config{suffix}.json").write_text(
        json.dumps(
            {
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "smear2cell_version": smear2cell.__version__,
                "n_slides": len(slides),
                "qc": [c.describe() for c in qc],
                "detector": detector.describe(),
                "tiling": asdict(configs[0]),
                "crop": configs[2].as_dict(),
                "roi": roi.describe() if roi is not None else None,
                "cell_encoder": (
                    {"name": getattr(encoder, "enc_name", args.cell_encoder),
                     "embed_dim": getattr(encoder, "embed_dim", None)}
                    if encoder is not None else None
                ),
            },
            indent=2,
            default=str,
        )
    )

    summary_path = out / f"summary{suffix}.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        n_ok = n_failed = 0
        for i, slide in enumerate(slides, 1):
            log.info("=== [%d/%d] %s ===", i, len(slides), slide.name)
            row = process_one_slide(slide, out, detector, qc, tissue, configs, args, encoder, roi)
            writer.writerow(row)
            f.flush()  # keep summary usable even if the batch is interrupted
            n_ok += row["status"] in ("ok", "skipped", "features_only")
            n_failed += row["status"] == "failed"

    log.info("batch complete: %d ok, %d failed. summary -> %s", n_ok, n_failed, summary_path)
    return 1 if n_failed and not n_ok else 0


if __name__ == "__main__":
    sys.exit(main())
