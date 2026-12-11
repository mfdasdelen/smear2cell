#!/bin/bash
# Bone-marrow aspirate smears, homogeneous smear: read the thin, readable band, best fields
# first, until 2000 cells per slide. Example output: docs/images/roi_bone_marrow.jpg
smear2cell-process --config bone_marrow --input /path/to/smears --out-dir out_bone_marrow
