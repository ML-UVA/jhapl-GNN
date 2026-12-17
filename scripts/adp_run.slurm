#!/bin/bash
#SBATCH -J adp_run
#SBATCH -p gpu
#SBATCH --gres=gpu:1
# GPUs this PyTorch build supports (sm_70+); the GTX 1080 Ti and Tesla P100 nodes are left out.
#SBATCH --constraint=rtx_4000|rtx_2080ti|rtx_4000_ada|a100_40gb|a100_80gb|a4000|a40|a16|a4500|rtx_6000|rtx_5080|h100_94gb
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --array=0-14%5
#SBATCH -o slurm-%x-%A_%a.out
# 5 folds x 3 seeds, same array index -> (fold, seed) as cv_run.slurm. Trains the 2 ADP models,
# re-scores the cap-150 Euclidean checkpoints and the logistic baseline on the shared rows.
# Submit from the repo root, after adp_prep.slurm: sbatch scripts/adp_run.slurm
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
"$PY" -m synapse_gnn.adp_cv run --fold $((SLURM_ARRAY_TASK_ID / 3)) --seed $((SLURM_ARRAY_TASK_ID % 3))
