#!/bin/bash
#SBATCH -J cv_split
#SBATCH -p cpu
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH --array=0-4
#SBATCH -o slurm-%x-%A_%a.out
# One task per fold. Submit from the repo root: sbatch scripts/cv_split.slurm
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
F=$SLURM_ARRAY_TASK_ID
"$PY" -m synapse_gnn.cv split --fold "$F"
"$PY" scripts/verify_split.py "outputs/block_split/cv/fold$F/splits" 50000
