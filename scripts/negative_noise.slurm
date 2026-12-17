#!/bin/bash
#SBATCH -J neg_noise
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH --array=0-4
#SBATCH -o slurm-%x-%A_%a.out
# One fold per task. Submit from the repo root: sbatch scripts/negative_noise.slurm
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
# python scripts/X.py puts scripts/ on the import path, not the repo root; synapse_gnn lives in the root.
export PYTHONPATH="$PWD"
"$PY" scripts/negative_noise.py --config synapse_gnn/config_cv_cap150.json --fold "$SLURM_ARRAY_TASK_ID" \
    --out outputs/block_split/negative_noise_cap150
