# Fix the leaking train/test split and evaluate at the real synapse rate

## Why
In `cache_PT_Pipeline_EUC`, every test neuron, synapse pair and candidate pair was also in train, and the test set picked the checkpoint. The old metrics therefore do not measure performance on unseen tissue.

## What changed
- **Split:** the volume is cut into 5 slabs along its longest axis (train 0, 1, 4; val 3; test 2). A neuron is kept only if its centroid and its soma are both in the same split's region and at least 25 um from any boundary between two splits, so both are at least 50 um apart between splits. Everything is asserted before saving.
- **Labels:** one copy per unordered synapse pair, and only pairs in the candidate graph.
- **Normalization:** uses train neurons only.
- **Training:** val picks the checkpoint, on PR-AUC at the real synapse rate (the single-split result below used balanced ROC-AUC). Test is scored once, at the end. New `dense` and `no_messages` training variants.
- **Cross-validation:** `synapse_gnn/cv.py` runs 5 blocked folds x 3 seeds over 7 models (150-epoch cap; no run reached it).
- **ADP through the same protocol (option ii):** `synapse_gnn/adp_cv.py` trains an ADP GNN (message edges weighted 1 + ADP value, decoder also gets the value) and an ADP decoder-only model, and scores them, the ADP value alone and the Euclidean checkpoints on the same rows: the test candidate pairs that have an ADP value. Euclidean checkpoints are re-scored, not retrained, and must match their recorded PR-AUC within 0.002.
- **Analysis scripts:** `scripts/negative_noise.py` measures how often training negatives are known synapses; `scripts/feature_importance.py` measures permutation importance (one feature shuffled among test neurons only).
- **Evaluation:** every candidate pair is scored once at the real synapse rate, in both directions (max), and never while it is a message edge. A logistic baseline and a GNN without message edges are scored on the same rows. The old protocol is kept as one row labelled "legacy protocol (direction-asymmetric)".

## Behaviour changes to know about
- **`run_threshold_analysis.sh` now stops with an error.** It calls `python -m synapse_gnn --build_data`, which now refuses to overwrite existing files: the source files (`x_features.pt` in `data_dir`, `intermediate_outputs/synapses.pt`) and any existing split. To run it, point the config at new, empty folders.
  - Its first step, `python -m ADP`, runs before that check and still rewrites `adp_graph_threshold_0.pt` and `adp_graph.pt` in `intermediate_outputs/`. Do not run the script there if you need those files.
  - The script is not tracked in git, so this PR does not change it.
  - The sweep does not test candidate-graph radii. The radius is fixed at 100 um between somas; `spatial_threshold_nm` only moved the old split's seeds.
- Splits, checkpoints and metrics are never overwritten. Each run needs new output folders.
- Configs need `paths.split_dir`, `seed`, `baseline` and the new `spatial_split` fields.
- `python -m synapse_gnn` with ADP edge weights stops with `NotImplementedError`, because `all_candidates.py` does not score edge weights. ADP is evaluated through `synapse_gnn.adp_cv` instead.
- Scripts under `scripts/` that import `synapse_gnn` need the repo root on `PYTHONPATH`; the Slurm wrappers export it.

## Result
5-fold blocked cross-validation, 3 seeds, at the real synapse rate. PR-AUC lift = PR-AUC / positive rate (random = 1), mean ± std over folds. Paired differences are within fold and seed.

**All test candidate pairs** (150-epoch cap):

| Model | PR-AUC lift |
|---|---|
| GNN, dense training | 11.21 ± 1.28 |
| GNN, no message edges | 10.98 ± 1.11 |
| GNN, current training | 10.73 ± 1.13 |
| logistic baseline | 8.83 ± 0.69 |
| axon length only | 7.49 ± 0.72 |
| soma distance only | 1.41 ± 0.06 |

Dense GNN − logistic +0.040 PR-AUC (5 of 5 folds); dense − no message edges +0.004 (4 of 5, within the seed spread of 0.005).

**Test candidate pairs that have an ADP value** (richer in synapses, so lift is lower and not comparable with the table above):

| Model | PR-AUC lift |
|---|---|
| ADP decoder-only | 10.16 ± 0.87 |
| ADP GNN | 10.06 ± 0.84 |
| ADP value alone | 9.03 ± 0.78 |
| Euclidean GNN (dense) | 7.28 ± 0.83 |
| Euclidean no-message | 7.14 ± 0.77 |
| logistic baseline | 5.80 ± 0.47 |

ADP GNN − Euclidean GNN +0.078 (5 of 5 folds): ADP information helps. ADP GNN − ADP decoder-only −0.003 (0 of 5): message passing over known synapses does not help, as in the Euclidean model. ADP decoder-only − ADP value alone +0.032 (5 of 5).

**Feature importance (dense Euclidean GNN):** shuffling axon length among test neurons removes 85% of the PR-AUC (largest drop in 5 of 5 folds, 3.8x the next, spine count).

Leaving out block 2, which the single-split run had already scored, changes no conclusion. Full tables, per-run GPU, noisy-negative shares and limitations in `synapse_gnn/RESULTS.md`.

## Testing
`python -m pytest tests` (73 tests, including one that runs each Slurm wrapper's setup and its script from outside the repo root). `scripts/verify_split.py` re-measures a saved split without using any of the split code and fails on any overlap, or on a centroid or soma gap below the buffer. Split sizes, duplicate-cell counts and limitations are in `synapse_gnn/RESULTS.md`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
