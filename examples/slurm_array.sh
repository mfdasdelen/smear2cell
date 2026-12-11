#!/bin/bash
# Many slides on a SLURM cluster: each array task processes one shard of the slide list;
# all tasks write into the same --out-dir. Keep --array in sync with --num-shards.
#SBATCH -J smear2cell
#SBATCH -o logs/smear2cell_%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH --array=0-3

mkdir -p logs
smear2cell-process --config bone_marrow --input /path/to/smears --out-dir out \
    --num-shards 4 --shard-index "$SLURM_ARRAY_TASK_ID" --workers 16
