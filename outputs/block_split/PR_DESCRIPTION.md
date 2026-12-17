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
- **README:** the findings section now gives the cross-validation result. The old Euclidean-beats-ADP result is kept, marked superseded, with the reasons it does not hold.
- **Evaluation:** every candidate pair is scored once at the real synapse rate, in both directions (max), and never while it is a message edge. A logistic baseline and a GNN without message edges are scored on the same rows. The old protocol is kept as one row labelled "legacy protocol (direction-asymmetric)".

## Behaviour changes to know about
- **`run_threshold_analysis.sh` now stops with an error.** It calls `python -m synapse_gnn --build_data`, which now refuses to overwrite existing files: the source files (`x_features.pt` in `data_dir`, `intermediate_outputs/synapses.pt`) and any existing split. To run it, point the config at new, empty folders.
  - Its first step, `python -m ADP`, runs before that check and still rewrites `adp_graph_threshold_0.pt` and `adp_graph.pt` in `intermediate_outputs/`. Do not run the script there if you need those files.
  - The script is not tracked in git, so this PR does not change it.
  - The sweep does not test candidate-graph radii. The radius is fixed at 100 um between somas; `spatial_threshold_nm` only moved the old split's seeds.
- A run's recorded commit gets `-dirty` only when a tracked code or config file differs from it (`synapse_gnn/**/*.py`, `synapse_gnn/**/*.json`, `scripts/*.py`, `scripts/*.slurm`). Editing `README.md` or `RESULTS.md` no longer marks runs dirty; scripts are now checked too.
- Splits, checkpoints and metrics are never overwritten. Each run needs new output folders.
- Configs need `paths.split_dir`, `seed`, `baseline` and the new `spatial_split` fields.
- `python -m synapse_gnn` with ADP edge weights stops with `NotImplementedError`, because `all_candidates.py` does not score edge weights. ADP is evaluated through `synapse_gnn.adp_cv` instead.
- Scripts under `scripts/` that import `synapse_gnn` need the repo root on `PYTHONPATH`; the Slurm wrappers export it.

## Result
5-fold blocked cross-validation, 3 seeds, at the real synapse rate. PR-AUC lift = PR-AUC / positive rate (random = 1). Values are mean ± std over folds (per fold: mean over 3 seeds). All numbers are from `synapse_gnn/RESULTS.md`.

**All test candidate pairs** (150-epoch cap; positive rate 1.22% to 1.97% per test block):

| Model | PR-AUC lift | ROC-AUC |
|---|---|---|
| GNN, dense training | 11.21 ± 1.28 | 0.842 ± 0.015 |
| GNN, no message edges | 10.98 ± 1.11 | 0.840 ± 0.015 |
| GNN, current training | 10.73 ± 1.13 | 0.840 ± 0.016 |
| logistic baseline | 8.83 ± 0.69 | 0.815 ± 0.012 |
| axon length only | 7.49 ± 0.72 | 0.763 ± 0.024 |
| soma distance only | 1.41 ± 0.06 | 0.589 ± 0.009 |
| random | 1.00 ± 0.00 | 0.500 ± 0.000 |

**Test candidate pairs that have an ADP value** (shared pairs, 1.39 to 1.64 million per test block; positive rate 2.37% to 3.09%, so lift is lower and not comparable with the table above):

| Model | PR-AUC lift | ROC-AUC |
|---|---|---|
| ADP decoder-only | 10.16 ± 0.87 | 0.817 ± 0.017 |
| ADP GNN | 10.06 ± 0.84 | 0.818 ± 0.016 |
| ADP value alone | 9.03 ± 0.78 | 0.786 ± 0.019 |
| Euclidean GNN (dense) | 7.28 ± 0.83 | 0.795 ± 0.019 |
| Euclidean no-message | 7.14 ± 0.77 | 0.792 ± 0.019 |
| logistic baseline | 5.80 ± 0.47 | 0.767 ± 0.016 |
| random | 1.00 ± 0.00 | 0.500 ± 0.000 |

**Paired PR-AUC differences**, same fold and seed: mean ± std over folds (std over seeds). "Without block 2" leaves out the test block the single-split run had already scored.

| Comparison | Rows | What it tests | All 5 folds | First better | Without block 2 | First better |
|---|---|---|---|---|---|---|
| GNN (dense) − no message edges | all | message passing over known synapses | +0.004 ± 0.004 (0.005) | 4 of 5 | +0.005 ± 0.004 (0.005) | 4 of 4 |
| GNN (dense) − logistic baseline | all | GNN against the same features in a linear model | +0.040 ± 0.013 (0.003) | 5 of 5 | +0.041 ± 0.015 (0.003) | 4 of 4 |
| ADP GNN − Euclidean GNN (dense) | shared | ADP information, same message edges | +0.078 ± 0.007 (0.004) | 5 of 5 | +0.078 ± 0.008 (0.003) | 4 of 4 |
| ADP GNN − ADP decoder-only | shared | ADP-weighted message passing | -0.003 ± 0.002 (0.004) | 0 of 5 | -0.003 ± 0.002 (0.004) | 0 of 4 |
| ADP decoder-only − ADP value alone | shared | what the model adds to the raw value | +0.032 ± 0.005 (0.003) | 5 of 5 | +0.031 ± 0.006 (0.003) | 4 of 4 |

- **ADP information helps**: +0.078 PR-AUC in all 5 folds, about 20x the seed-to-seed spread, mainly as a per-pair decoder input.
- **Message passing over known synapses has no measurable effect** in either model (+0.004 Euclidean, within the seed spread; -0.003 ADP).
- **The GNN beats the logistic baseline** in all 5 folds, from the nonlinear model on node features, not from the graph.
- Leaving out block 2 changes no conclusion.

**Feature importance** (dense Euclidean GNN): one feature shuffled among test neurons only, 3 times per feature; message edges and scored rows unchanged. Drop = unshuffled PR-AUC (0.188 ± 0.042) minus shuffled PR-AUC, mean ± std over folds (std over seeds).

| Feature | PR-AUC drop | Drop / PR-AUC | Largest drop in |
|---|---|---|---|
| axon length | +0.160 ± 0.039 (0.003) | 84.7% | 5 of 5 folds |
| spine count | +0.042 ± 0.011 (0.011) | 22.6% | 0 of 5 |
| apical dendrite length | +0.034 ± 0.014 (0.010) | 17.3% | 0 of 5 |
| basal dendrite length | +0.029 ± 0.009 (0.006) | 15.5% | 0 of 5 |
| total spine volume | +0.021 ± 0.008 (0.009) | 10.9% | 0 of 5 |
| max axon reach | +0.018 ± 0.005 (0.003) | 9.4% | 0 of 5 |
| max dendrite reach | +0.014 ± 0.003 (0.003) | 7.5% | 0 of 5 |
| soma volume | +0.002 ± 0.001 (0.001) | 1.4% | 0 of 5 |

Axon length carries most of the model: 3.8x the next drop (spine count). Drops do not add up, and correlated features share credit. Only the Euclidean dense model was measured.

Full per-fold tables, per-run GPU, noisy-negative shares and limitations are in `synapse_gnn/RESULTS.md`.

## Testing
`python -m pytest tests` (74 tests, including one that runs each Slurm wrapper's setup and its script from outside the repo root). `scripts/verify_split.py` re-measures a saved split without using any of the split code and fails on any overlap, or on a centroid or soma gap below the buffer. Split sizes, duplicate-cell counts and limitations are in `synapse_gnn/RESULTS.md`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
