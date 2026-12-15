#!/bin/bash
#SBATCH -J cv_run
#SBATCH -p gpu
#SBATCH --gres=gpu:1
# GPUs this PyTorch build supports (sm_70+); the GTX 1080 Ti and Tesla P100 nodes are left out.
#SBATCH --constraint=rtx_4000|rtx_2080ti|rtx_4000_ada|a100_40gb|a100_80gb|a4000|a40|a16|a4500|rtx_6000|rtx_5080|h100_94gb
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --array=0-14%5
#SBATCH -o slurm-%x-%A_%a.out
# 5 folds x 3 seeds, at most 5 GPUs at once. Each task trains 3 models and fits the baselines.
# Submit from the repo root, after cv_split.slurm: sbatch scripts/cv_run.slurm
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
CONFIG="${CONFIG:-synapse_gnn/config_full.json}"  # sbatch --export=ALL,CONFIG=... to use another
"$PY" -m synapse_gnn.cv --config "$CONFIG" run --fold $((SLURM_ARRAY_TASK_ID / 3)) --seed $((SLURM_ARRAY_TASK_ID % 3))
