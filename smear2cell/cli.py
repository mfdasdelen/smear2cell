"""Command-line interface: ``smear2cell {detect,extract,process}``.

A thin shell wrapper over the Python API, roughly equivalent to the reference
``wsi_inference.py`` + ``dedupe_and_crop.py`` scripts but driven by the new stage
objects. Detectors that need Torch/Ultralytics are imported only when used, so
``smear2cell --help`` works with just the core install.

Examples
--------
    # Stage 1+2: tile -> QC -> detect -> per-slide HDF5
    smear2cell detect --input slide.tiff --out-dir out/ --detector yolo \\
        --weights weights/wbc_seg_pbs.pt --brightness

    # Stage 3: dedup + crop from an existing HDF5
    smear2cell extract --detections out/slide.h5 --slide slide.tiff \\
        --out-dir out/cells --crop 144 --iou-thresh 0.9

    # End to end
    smear2cell process --input slide.tiff --out-dir out/ --detector yolo \\
        --weights weights/wbc_seg_pbs.pt --brightness --crop 144
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import configure_logging
from .config import ExecutionConfig, TilingConfig
from .detections import Detections
from .io import slide_name
from .logging_utils import get_logger
from .processor import SlideProcessor
from .qc.filters import BlurQC, BrightnessQC, SaturationQC

_log = get_logger("cli")

# Whole-slide formats only; plain images (.png/.jpg/...) need an explicit --ext so a
# slide folder's thumbnails or earlier outputs are never processed as slides.
_SLIDE_EXTS = {
    ".svs", ".tiff", ".tif", ".mrxs", ".ndpi", ".zif", ".dzi", ".bif", ".scn", ".dcm", ".czi",
}


def _iter_slides(inp: Path, ext: str | None, recursive: bool) -> list[Path]:
    if inp.is_file() or inp.suffix.lower() == ".dzi":
        return [inp]
    if not inp.is_dir():
        raise SystemExit(f"--input not found: {inp}")
    it = list(inp.rglob("*") if recursive else inp.iterdir())
    exts = {ext.lower()} if ext else _SLIDE_EXTS
    matched = [p for p in it if p.suffix.lower() in exts]
    # A DICOM series (folder of .dcm files) is one slide -> collapse to the folder.
    dcm_dirs = sorted({p.parent for p in matched if p.suffix.lower() == ".dcm"})
    others = sorted(p for p in matched if p.suffix.lower() != ".dcm")
    return others + dcm_dirs


def _build_qc(args) -> list:
    qc = []
    if getattr(args, "brightness", False):
        qc.append(BrightnessQC(low=args.dark_thresh, high=args.bright_thresh))
    if getattr(args, "saturation", False):
        qc.append(SaturationQC(min_saturation=args.min_saturation))
    if getattr(args, "blur", False):
        qc.append(BlurQC(min_variance=args.blur_min_variance))
    if getattr(args, "qc_model", None):
        from .qc.model import ModelQC

        qc.append(ModelQC(args.qc_model, threshold=args.qc_thresh, device=args.device))
    return qc


def _build_detector(args):
    if args.detector == "yolo":
        from .detection.yolo import YOLODetector

        if not args.weights:
            raise SystemExit("--weights is required for --detector yolo")
        return YOLODetector(
            args.weights,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.tile,
            device=args.device,
        )
    if args.detector == "otsu":
        from .detection.classical import OtsuNucleiDetector

        return OtsuNucleiDetector(min_area=args.min_area)
    raise SystemExit(f"unknown detector {args.detector!r}")


def _configs(args) -> tuple[TilingConfig, ExecutionConfig]:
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
    return tiling, execution


def _cmd_detect(args, *, extract: bool = False) -> None:
    tiling, execution = _configs(args)
    qc = _build_qc(args)
    detector = _build_detector(args)
    tissue = "auto" if args.tissue else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for slide in _iter_slides(Path(args.input), args.ext, args.recursive):
        name = slide_name(slide)
        h5_path = out_dir / f"{name}.h5"
        if args.skip_existing and h5_path.exists():
            _log.info("skip existing %s", slide.name)
            continue
        _log.info("processing %s", slide.name)
        try:
            with SlideProcessor(slide, tiling=tiling, execution=execution) as proc:
                if extract:
                    proc.process(
                        detector,
                        output_dir=out_dir / "cells" / name,
                        qc=qc,
                        tissue=tissue,
                        entire_slide=not args.tissue,
                        crop_size=args.crop,
                        iou_thresh=args.iou_thresh,
                        max_cells=args.max_cells,
                        save_detections=h5_path,
                        save_overlay=args.save_overlay,
                    )
                else:
                    selection = proc.select_tiles(
                        qc=qc, tissue=tissue, entire_slide=not args.tissue
                    )
                    detections = proc.detect_cells(selection, detector)
                    detections.save(h5_path)
                    if args.save_overlay:
                        selection.save_overlay(out_dir / f"{name}_qc_overlay.png")
        except Exception as exc:  # noqa: BLE001
            _log.error("FAILED %s: %s", slide.name, exc)


def _cmd_extract(args) -> None:
    _, execution = _configs(args)
    detections = Detections.load(args.detections)
    slide = args.slide or detections.metadata.get("slide_path")
    if not slide:
        raise SystemExit("could not determine slide path; pass --slide")
    with SlideProcessor(slide, execution=execution) as proc:
        proc.extract_cells(
            detections,
            output_dir=args.out_dir,
            crop_size=args.crop,
            deduplicate=not args.no_dedup,
            iou_thresh=args.iou_thresh,
            max_cells=args.max_cells,
            ratio=args.ratio,
            seed=args.seed,
            metadata_format=args.metadata_format,
        )


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--overlap", type=int, default=0)
    p.add_argument("--level", type=int, default=None)
    p.add_argument("--mag", type=float, default=None, help="detection target magnification")
    p.add_argument("--qc-level", type=int, default=None,
                   help="run QC at this pyramid level (coarser than detection = faster)")
    p.add_argument("--qc-mag", type=float, default=None,
                   help="run QC at this magnification (default: same as detection)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", type=str, default="auto",
                   help='"auto" (GPU if available), "cuda:0", "0", or "cpu"')


def _add_qc(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tissue", action="store_true", help="enable tissue detection pre-filter")
    p.add_argument("--brightness", action="store_true")
    p.add_argument("--dark-thresh", type=float, default=120.0)
    p.add_argument("--bright-thresh", type=float, default=250.0)
    p.add_argument("--saturation", action="store_true")
    p.add_argument("--min-saturation", type=float, default=0.05)
    p.add_argument("--blur", action="store_true")
    p.add_argument("--blur-min-variance", type=float, default=100.0)
    p.add_argument("--qc-model", type=str, default=None, help="path to a Torch QC checkpoint")
    p.add_argument("--qc-thresh", type=float, default=0.5)


def _add_detector(p: argparse.ArgumentParser) -> None:
    p.add_argument("--detector", choices=["yolo", "otsu"], default="yolo")
    p.add_argument("--weights", type=str, default=None, help="detector weights (YOLO)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5, help="in-tile NMS IoU")
    p.add_argument("--min-area", type=int, default=80, help="otsu detector min blob area")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smear2cell", description=__doc__)
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("detect", "process"):
        sp = sub.add_parser(name, help=f"{name} slides")
        sp.add_argument("--input", required=True)
        sp.add_argument("--out-dir", required=True)
        sp.add_argument("--ext", default=None, help="slide extension when --input is a dir")
        sp.add_argument("--recursive", action="store_true")
        sp.add_argument("--skip-existing", action="store_true")
        sp.add_argument("--save-overlay", action="store_true")
        _add_common(sp)
        _add_qc(sp)
        _add_detector(sp)
        if name == "process":
            sp.add_argument("--crop", type=int, default=144)
            sp.add_argument("--iou-thresh", type=float, default=0.75, help="dedup IoU")
            sp.add_argument("--max-cells", type=int, default=0)

    ex = sub.add_parser("extract", help="dedup + crop from an existing HDF5")
    ex.add_argument("--detections", required=True)
    ex.add_argument("--slide", default=None, help="slide path (defaults to the one in the HDF5)")
    ex.add_argument("--out-dir", required=True)
    ex.add_argument("--crop", type=int, default=144)
    ex.add_argument("--iou-thresh", type=float, default=0.75)
    ex.add_argument("--no-dedup", action="store_true")
    ex.add_argument("--max-cells", type=int, default=0)
    ex.add_argument("--ratio", type=float, default=1.0)
    ex.add_argument("--seed", type=int, default=0)
    ex.add_argument("--metadata-format", default="csv", choices=["csv", "parquet", "h5"])
    _add_common(ex)
    return parser


def main(argv=None) -> None:
    from . import resolve_device

    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    args.device = resolve_device(args.device)
    if args.command == "detect":
        _cmd_detect(args, extract=False)
    elif args.command == "process":
        _cmd_detect(args, extract=True)
    elif args.command == "extract":
        _cmd_extract(args)


if __name__ == "__main__":
    main()
