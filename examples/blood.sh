#!/bin/bash
# Peripheral-blood smears: read the monolayer behind the feathered edge, best fields
# first, until 500 cells per slide. Example output: docs/images/roi_blood.jpg
smear2cell-process --config blood --input /path/to/smears --out-dir out_blood

# Other reading modes:
#   --roi research    the best 20% of the smear (more cells, still the readable region)
#   --roi all         the whole smear, tile QC only (as many cells as possible)
