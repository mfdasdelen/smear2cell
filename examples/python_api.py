"""Process one smear from Python: ROI selection -> cell detection -> single-cell crops.

    python examples/python_api.py slide.svs out/
"""

import sys
from pathlib import Path

import smear2cell
from smear2cell import CropConfig, TilingConfig
from smear2cell.detection import YOLODetector
from smear2cell.pipeline.weights import resolve_weights
from smear2cell.roi import SmearROISelector
from smear2cell.visualization import save_image

slide, out = sys.argv[1], Path(sys.argv[2])
device = smear2cell.resolve_device("auto")
detector = YOLODetector(resolve_weights(None), conf=0.25, imgsz=512, device=device)
# Blood. Bone marrow: specimen="bm" (2000 cells), particles=True for aspirates with spicules.
roi = SmearROISelector(mode="clinical", specimen="pb")

with smear2cell.SlideProcessor(slide, tiling=TilingConfig(tile_size=512, overlap=64)) as proc:
    # 25 um crops when the slide knows its pixel size, else 144 px; both resized to 256 px.
    size = {"crop_size_um": 25} if proc.geometry.mpp else {"crop_size": 144}
    result = proc.process(
        detector,
        output_dir=out / "crops",
        roi=roi,
        crop=CropConfig(output_size=256, **size),
        iou_thresh=0.75,
        save_detections=out / "detections.h5",
    )
    overlay = result.roi.overlay(proc.get_thumbnail(), result.selection.accepted)
    save_image(overlay, out / "roi.png")

print(f"{len(result.cells)} cells -> {out / 'crops'}; ROI overlay -> {out / 'roi.png'}")
