# smear2cell

Turn hematology smear whole-slide images into single-cell images — read from the part of the
smear a hematologist would read.

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

| Peripheral blood | Bone marrow smear | Bone marrow with particles |
|:---:|:---:|:---:|
| <img src="docs/images/roi_blood.jpg" height="360"> | <img src="docs/images/roi_bone_marrow.jpg" height="360"> | <img src="docs/images/roi_bone_marrow_particles.jpg" height="360"> |
| `--config blood` | `--config bone_marrow` | `--config bone_marrow_particles` |

<sub>Blue → red: how readable each area is. Green: fields read, best first, until the cell
target. Yellow outline: detected marrow particles. Real slides processed with the presets above.</sub>

## Install

```bash
git clone https://github.com/marrlab/smear2cell && cd smear2cell
pip install -e ".[pipeline]"
```

A GPU is recommended. The cell detector (YOLO26s) downloads from HuggingFace on first use.

## Run

```bash
smear2cell-process --config blood                 --input smears/ --out-dir out/   # peripheral blood
smear2cell-process --config bone_marrow           --input smears/ --out-dir out/   # bone marrow smear
smear2cell-process --config bone_marrow_particles --input smears/ --out-dir out/   # marrow with particles
```

`--input` is a slide or a folder (searched recursively): `.svs .tif(f) .ndpi .mrxs .scn .bif
.zif .dzi .czi` and DICOM series. Choose how much of the smear to read with `--roi`:

| `--roi` | Reads | Cells per slide |
|---|---|---|
| `clinical` (default) | best fields first, like a manual differential | 500 blood / 2000 marrow (`--target-cells`) |
| `research` | the best 20% of the smear (`--roi-keep`) | all cells in that region |
| `all` | the whole smear, tile QC only | as many as possible |

Cytospins (no smear direction) use `--config cytospin`. All flags: `smear2cell-process --help`.

## Outputs

```
out/
├── overlays/<slide>_roi.png      where it read (as above) — check these first
├── crops/<slide>/*.png           one image per cell (25 µm, 256 px)
├── crops/<slide>/<slide>_cells.csv   cell coordinates + crop paths
├── detections/<slide>.h5         all detections (boxes, scores; masks with --model seg)
├── examples/<slide>/             tiles with detections drawn, for a quick quality check
├── thumbnails/  summary.csv  run_config.json
```

## Run it with Claude Code

Open this repository in [Claude Code](https://claude.com/claude-code) and ask, e.g.
*"process the smears in /data/smears"*. The bundled skill (`.claude/skills/smear2cell`) asks for
the specimen and reading mode, runs a pilot slide, checks the ROI overlays, suggests another
strategy if the selection looks wrong, then processes the rest.

## More

- `examples/` — the three commands above, a SLURM array script and a Python API example.
- Cell masks: `--model seg` adds whole-cell segmentation masks to `detections/*.h5`.
- Cell embeddings: `--extract-features` encodes every crop (default encoder: SuperBloom).
- Tests: `pip install -e ".[dev]" && pytest`.

## License

MIT — see [LICENSE](LICENSE). Developed at the Marr Lab, Helmholtz Munich.
