#!/bin/bash
#SBATCH -J cv_run
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --array=0-14%5
#SBATCH -o slurm-%x-%A_%a.out
# 5 folds x 3 seeds, at most 5 GPUs at once. Each task trains 3 models and fits the baselines.
# Submit from the repo root, after cv_split.slurm: sbatch scripts/cv_run.slurm
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
"$PY" -m synapse_gnn.cv run --fold $((SLURM_ARRAY_TASK_ID / 3)) --seed $((SLURM_ARRAY_TASK_ID % 3))
