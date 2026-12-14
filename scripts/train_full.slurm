#!/bin/bash
#SBATCH -J block_train
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o slurm-%x-%j.out
# Submit from the repo root, after split_full.slurm: sbatch scripts/train_full.slurm
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
git rev-parse HEAD
"$PY" -m synapse_gnn --config synapse_gnn/config_full.json --skip_viz
