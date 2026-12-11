---
name: smear2cell
description: >-
  Turn hematology smear whole-slide images (peripheral blood, bone-marrow aspirates, cytospins)
  into single-cell crops with the smear2cell pipeline: smear-aware region-of-interest selection →
  YOLO cell detection → deduplication → per-cell crops. Use when the user has slides
  (.svs/.tif/.tiff/.ndpi/.mrxs/.scn/.bif/.zif/.dzi/.czi or DICOM folders) to process, mentions
  smear2cell / smear2cell-process, or wants single cells, a differential-like cell set, or an ROI
  check from smears.
---

# smear2cell: smears → single cells, reliably

The user only provides slides. You choose the preset, run a pilot, **look at the ROI overlay**,
fix the strategy if needed, then process everything. Flags, presets and troubleshooting:
[reference.md](reference.md).

## 1. Ask (only what you can't infer)

Ask in one go (AskUserQuestion), skipping anything the user already said:

1. **Where are the slides**, and where should outputs go (default: `<input>_smear2cell/`)?
2. **Specimen** → preset:
   - Peripheral blood → `blood`
   - Bone-marrow smear → `bone_marrow`
   - Bone-marrow aspirate with particles (spicules) → `bone_marrow_particles`
   - Cytospin (BAL, CSF, …; round spot, no smear direction) → `cytospin`
   - Not sure → `bone_marrow` for marrow; the pilot overlay will tell (step 3)
3. **Mode** → `--roi`:
   - **Clinical, most strict** (default) → `clinical`: best fields first until 500 (blood) or 2000
     (marrow) cells, like a manual differential.
   - **Research** → `research`: the whole readable region (best 20% of the smear).
   - **As much as possible** → `all`: the whole smear, tile QC only.

## 2. Preflight

```bash
smear2cell-process --help >/dev/null && echo ok          # else: pip install -e ".[pipeline]" in the repo
python -c "import smear2cell; print(smear2cell.resolve_device('auto'))"   # cuda:0 expected; CPU is slow
python -c "from smear2cell.pipeline.weights import resolve_weights; print(resolve_weights(None))"
```

If the weights download fails, ask for a local checkpoint and pass `--weights <best.pt>` (or set
`SMEAR2CELL_WEIGHTS`). Count the slides you'll process and tell the user.

## 3. Pilot on 1–2 slides, then check the ROI

```bash
smear2cell-process --config <preset> --roi <mode> --input <slides> --out-dir <out>/pilot --limit 2
```

Then check, every time:

1. `<out>/pilot/summary.csv`: `status` is `ok`, and `n_crops` reaches the target in clinical mode
   (500 blood, 2000 marrow).
2. **View `overlays/<slide>_roi.png` with the Read tool.** Blue → red is the readability score,
   green is what was read, yellow outlines are particles. Good selections:
   - **Blood**: green band behind the feathered edge, where red cells just touch. Not the thick
     start of the smear, not the ragged edge itself.
   - **Bone-marrow smear**: green in the thin band where cells lie separately, toward the
     feathered end.
   - **Marrow with particles**: green in the cellular rims and trails next to yellow particles.
3. View one `examples/<slide>/mid_*.png`: boxes should sit on cells.

If the selection looks wrong, say what you see and **offer the alternatives below** (ask; don't
switch silently). Run each one into its own folder (`<out>/pilot_<strategy>`) and compare the
overlays side by side.

| What you see | Offer |
|---|---|
| Marrow smear with visible particles, green far from them | `bone_marrow_particles` |
| Particle preset reads only a crowded rim, or the log says `using the standard score` on most slides | `bone_marrow` |
| Green on thick, overlapping areas (blood) | `--roi research` to see the whole readable band; or `--specimen bm` if the slide is actually marrow |
| Green on the very edge, or very thin, sparse fields | `--specimen pb`/`bm` swap (wrong specimen score), or `--roi research` |
| Clinical mode stops below the cell target | `--roi research`, or `--roi all` for a small or poor smear |
| Too many fields dropped as blurred (few green tiles, low `n_crops`) | `--blur-rel 0.15` (default 0.3), or `--blur-rel 0` |
| Round spot with no smear direction | `cytospin` |
| Whole smear wanted regardless of quality | `--roi all` |

## 4. Full run

Same command without `--limit`, writing to `<out>` (`skip_existing` resumes interrupted runs).
Run it in the background and report progress per slide (`[done] … cells N` lines). On a SLURM
cluster with many slides, offer `examples/slurm_array.sh` (`--num-shards K --shard-index i`).

## 5. Final check and report

- `summary*.csv`: every slide `ok`; list `failed` slides with their `error`.
- Cells per slide (min/median/max), and flag slides below the clinical target.
- View 2–3 random `overlays/*_roi.png` to confirm the strategy held across the cohort.
- Report the exact command, the output folder, and where crops and the cell tables are.
