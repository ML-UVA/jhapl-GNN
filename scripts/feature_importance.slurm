#!/bin/bash
#SBATCH -J feat_imp
#SBATCH -p gpu
#SBATCH --gres=gpu:1
# GPUs this PyTorch build supports (sm_70+); the GTX 1080 Ti and Tesla P100 nodes are left out.
#SBATCH --constraint=rtx_4000|rtx_2080ti|rtx_4000_ada|a100_40gb|a100_80gb|a4000|a40|a16|a4500|rtx_6000|rtx_5080|h100_94gb
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --array=0-14%5
#SBATCH -o slurm-%x-%A_%a.out
# 5 folds x 3 seeds (same index -> (fold, seed) as cv_run.slurm), dense cap-150 checkpoints.
# Submit from the repo root: sbatch scripts/feature_importance.slurm
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
# python scripts/X.py puts scripts/ on the import path, not the repo root; synapse_gnn lives in the root.
export PYTHONPATH="$PWD"
"$PY" scripts/feature_importance.py run --config synapse_gnn/config_cv_cap150.json \
    --fold $((SLURM_ARRAY_TASK_ID / 3)) --seed $((SLURM_ARRAY_TASK_ID % 3)) \
    --out outputs/block_split/feature_importance_cap150
