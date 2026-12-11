# smear2cell reference

## Presets (`--config <name>`, in `smear2cell/pipeline/configs/`)

| Preset | Specimen | ROI | Tile / overlap | Cell target | Validated on |
|---|---|---|---|---|---|
| `blood` (default) | pb | clinical | 512 / 64 | 500 | MLL-MDS, 353 slides |
| `bone_marrow` | bm | clinical | 1024 / 0 | 2000 | pediatric leukemia BM, 246 slides |
| `bone_marrow_particles` | bm + particles | clinical | 1024 / 0 | 2000 | Heroldcyto BM, 418 slides |
| `cytospin` | — | all | 512 / 256 (+ deepest-tile dedup) | — | BAL cytospins |

All use the YOLO26s cell detector at confidence 0.25 and 25 µm crops resized to 256 px (cytospin:
40 µm). A command-line flag always overrides the preset; `--config my.yaml` loads your own.

## Flags you will actually use

| Flag | Meaning |
|---|---|
| `--input DIR\|FILE`, `--out-dir DIR` | slides (searched recursively) and output folder |
| `--roi clinical\|research\|all` | best fields until the target / best 20% of the smear / whole smear |
| `--specimen pb\|bm` | which fitted readability score (and default target: 500 / 2000) |
| `--particles` / `--no-particles` | particle-guided reading for marrow aspirates |
| `--target-cells N` | clinical-mode cell target |
| `--roi-keep F` | research-mode fraction of the smear (default 0.20) |
| `--blur-rel F` | drop fields sharper than less than F × the median field (default 0.3, 0 = off) |
| `--limit N` | only the first N slides (pilots) |
| `--slide-list FILE` | explicit slide paths, one per line |
| `--num-shards K --shard-index i` | split the slides over K jobs (SLURM arrays) |
| `--weights PATH` | local detector checkpoint (else HuggingFace, cached) |
| `--model seg` | segmentation model: whole-cell masks in `detections/*.h5` |
| `--extract-features` | encode every crop into `features/<slide>.h5` |
| `--device auto\|cpu\|cuda:0`, `--batch`, `--workers` | runtime |

## How the ROI works

The thumbnail is split into coarse cells scored on staining density and smear geometry: the
smear axis and its direction (start → feathered end) are inferred per slide, and the score
combines position along the smear, local density relative to the slide, field density and
coverage. Score weights were fitted on expert-annotated fields (marrow: pediatric expert ROIs,
AUC 0.89; blood: MLL good/bad fields, AUC 0.85). Clinical mode reads fields best-first and stops
once the **deduplicated** cell count reaches the target, keeping all cells of every field read.
Particle mode detects marrow particles (colourful, dense, > 0.04 mm²) and reads their rims and
trails; under 0.3 mm² of particles it falls back to the standard score (logged as
`using the standard score`). Blurred fields are dropped relative to the slide's own sharpness.

## Outputs

| Path | Content |
|---|---|
| `overlays/<slide>_roi.png` | ROI score (blue → red), fields read (green), particles (yellow) |
| `overlays/<slide>_qc.png` | accepted / rejected tiles |
| `crops/<slide>/*.png` | one image per cell: `<slide>_cellNNNNNN_x<X>_y<Y>.png` |
| `crops/<slide>/<slide>_cells.csv` | `cell_id, x, y, width, height, confidence, tile_x, tile_y, crop_path` |
| `detections/<slide>.h5` | every raw detection (level-0 coordinates); `cell_ids >= 0` marks the cells kept |
| `examples/<slide>/` | high / mid / low / zero-detection tiles with boxes |
| `summary.csv` | per slide: status, tiles, detections, cells, seconds, error |
| `run_config.json` | the exact settings used |

Load detections in Python: `from smear2cell import Detections; d = Detections.load(path)`;
`d.bitmask(i)` gives a cell's mask with `--model seg`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Could not download the default det weights` | no internet / HF blocked: `--weights /path/best.pt` |
| `no kernel image is available` (CUDA) | the installed torch lacks this GPU's architecture: install a matching torch build, or `--device cpu` |
| `.czi` fails to open | `pip install aicspylibczi` (part of `[pipeline]`) |
| `.mrxs`/`.ndpi`/`.svs` fail | OpenSlide missing: `pip install openslide-bin openslide-python` |
| a slide is skipped | `skip_existing` is on: its cell table exists; use a new `--out-dir` to redo |
| CUDA out of memory | lower `--batch` (1024-px tiles: 8–16) |
| very slow | check `--device` resolved to a GPU in the log; raise `--workers` for slow storage |
