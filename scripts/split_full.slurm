#!/bin/bash
#SBATCH -J block_split
#SBATCH -p cpu
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o slurm-%x-%j.out
# Submit from the repo root: sbatch scripts/split_full.slurm
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
git rev-parse HEAD
"$PY" -m synapse_gnn --config synapse_gnn/config_full.json --split_only
"$PY" scripts/verify_split.py outputs/block_split/full_euc_soma/splits 50000
