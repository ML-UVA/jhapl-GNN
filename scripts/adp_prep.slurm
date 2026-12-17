#!/bin/bash
#SBATCH -J adp_prep
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=120G
#SBATCH -t 00:30:00
#SBATCH -o slurm-%x-%j.out
# One ADP value per unordered pair, from adp_data.pkl. Submit from the repo root.
set -euo pipefail
PY="$HOME/.conda/envs/edge_classification_gnn/bin/python"
"$PY" -m synapse_gnn.adp_cv prep
