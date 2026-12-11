#!/bin/bash
# Bone-marrow aspirates with particles (spicules): read the cellular rim and trail around
# detected particles, as a pathologist does, until 2000 cells per slide. Slides without
# enough particles fall back to the bone_marrow strategy automatically.
# Example output: docs/images/roi_bone_marrow_particles.jpg
smear2cell-process --config bone_marrow_particles --input /path/to/smears --out-dir out_particles
