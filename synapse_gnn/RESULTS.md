# Results: leak-free block split

## 5-fold blocked cross-validation, 150-epoch cap (main result)
Same splits, protocol and models as the 50-epoch run below; only `training.epochs` (50 -> 150) and `cv.out_dir` differ (`synapse_gnn/config_cv_cap150.json`). Runs: `sbatch --export=ALL,CONFIG=synapse_gnn/config_cv_cap150.json scripts/cv_run.slurm` (job 7174901, commit `adb40ae`); table from `python -m synapse_gnn.cv --config synapse_gnn/config_cv_cap150.json report`, saved in `outputs/block_split/cv_cap150/cv_table.md`.

**No run hit the cap.** All 45 trained models (5 folds x 3 seeds x 3 variants) stopped early; the longest ran 85 epochs and the latest chosen epoch was 75 (dense 19-75, no message edges 13-54, current 14-58).

| Model | Test block 0 | Test block 1 | Test block 2 | Test block 3 | Test block 4 | Lift mean ± std | ROC-AUC mean ± std |
|---|---|---|---|---|---|---|---|
| *positive rate* | 1.22% | 1.97% | 1.75% | 1.84% | 1.55% | | |
| GNN (current training) | 9.47 | 10.08 | 10.25 | 11.93 | 11.91 | 10.73 ± 1.13 | 0.840 ± 0.016 |
| GNN (dense training) | 9.71 | 10.74 | 10.53 | 12.38 | 12.70 | 11.21 ± 1.28 | 0.842 ± 0.015 |
| trained without message edges | 9.70 | 10.34 | 10.57 | 12.12 | 12.17 | 10.98 ± 1.11 | 0.840 ± 0.015 |
| logistic baseline | 8.18 | 8.55 | 8.29 | 9.47 | 9.69 | 8.83 ± 0.69 | 0.815 ± 0.012 |
| soma distance only | 1.50 | 1.35 | 1.38 | 1.37 | 1.44 | 1.41 ± 0.06 | 0.589 ± 0.009 |
| axon length only | 6.41 | 7.43 | 7.29 | 8.18 | 8.12 | 7.49 ± 0.72 | 0.763 ± 0.024 |
| random | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 ± 0.00 | 0.500 ± 0.000 |

Cells: PR-AUC lift per fold (mean over 3 seeds); last two columns are mean ± std across folds.

Paired PR-AUC differences, same fold and seed: mean ± std over folds (std over seeds). Without block 2 = the 4 folds whose test block the single-split run never scored.

| Comparison | All 5 folds | First better | Without block 2 | First better |
|---|---|---|---|---|
| GNN (dense) − trained without message edges | +0.004 ± 0.004 (0.005) | 4 of 5 | +0.005 ± 0.004 (0.005) | 4 of 4 |
| GNN (dense) − logistic baseline | +0.040 ± 0.013 (0.003) | 5 of 5 | +0.041 ± 0.015 (0.003) | 4 of 4 |
| GNN (dense) − GNN (current training) | +0.008 ± 0.004 (0.003) | 5 of 5 | +0.009 ± 0.005 (0.004) | 4 of 4 |
| GNN (dense) − soma distance only | +0.165 ± 0.039 (0.003) | 5 of 5 | +0.166 ± 0.045 (0.003) | 4 of 4 |
| trained without message edges − logistic baseline | +0.036 ± 0.011 (0.003) | 5 of 5 | +0.035 ± 0.012 (0.003) | 4 of 4 |

- **The GNN beats the logistic baseline in all 5 folds** (lift 11.2 against 8.8), with or without block 2.
- **Message passing over known nearby synapses: no measurable effect** (+0.004, within seed spread; block 2 differs by 0.04 lift). Dense minus no-message is +0.004 PR-AUC against a seed-to-seed spread of 0.005; dense is ahead in the 4 folds without block 2 and behind in block 2 (lift 10.53 against 10.57). The report's "conclusion changes" flag on this row comes only from that one fold.
- **The cap barely mattered.** Against the 50-epoch run, mean lift moved by +0.13 (current), +0.04 (dense), +0.04 (no message edges); the logistic and single-feature baselines are identical (they do not train epochs).
- GPUs: A16 (jaguar02) for tasks 0, 5, 9, 14; Quadro RTX 4000 (jaguar05, adriatic01) for the other 11.

## 5-fold blocked cross-validation, 50-epoch cap (superseded by the run above)
Fold f tests block f and validates on block f+1 (mod 5); each fold has its own buffered split, all five passing `scripts/verify_split.py` (job 7174639). Every run selects its checkpoint on val PR-AUC over all val candidate pairs. Within a fold, all 7 models and all 3 seeds score the same test rows (checked by hash). Runs: `sbatch scripts/cv_split.slurm`, then `scripts/cv_run.slurm` on commit `07af8f1`; table from `python -m synapse_gnn.cv report` (report code `623d6d1`), saved in `outputs/block_split/cv/cv_table.md`.

Runs on commit `07af8f1`, 5 folds x 3 seeds. Cells: mean ± std over folds (std over seeds). PR-AUC depends on each test block's positive rate, so compare across folds with lift (PR-AUC / positive rate; random = 1).

| Model | ROC-AUC | PR-AUC (within fold only) | PR-AUC lift | Precision @ val threshold | Recall @ val threshold |
|---|---|---|---|---|---|
| GNN (current training) | 0.839 ± 0.015 (0.001) | 0.177 ± 0.037 (0.003) | 10.595 ± 1.019 (0.155) | 0.251 ± 0.021 (0.010) | 0.313 ± 0.084 (0.013) |
| GNN (dense training) | 0.842 ± 0.015 (0.001) | 0.187 ± 0.042 (0.003) | 11.173 ± 1.255 (0.187) | 0.261 ± 0.022 (0.007) | 0.311 ± 0.084 (0.009) |
| trained without message edges | 0.840 ± 0.015 (0.001) | 0.183 ± 0.039 (0.002) | 10.943 ± 1.090 (0.126) | 0.261 ± 0.021 (0.006) | 0.304 ± 0.097 (0.007) |
| logistic baseline | 0.815 ± 0.012 (0.000) | 0.148 ± 0.029 (0.000) | 8.835 ± 0.694 (0.008) | 0.226 ± 0.030 (0.002) | 0.289 ± 0.104 (0.002) |
| soma distance only | 0.589 ± 0.009 (0.000) | 0.023 ± 0.003 (0.000) | 1.409 ± 0.061 (0.000) | 0.028 ± 0.004 (0.000) | 0.171 ± 0.036 (0.000) |
| axon length only | 0.763 ± 0.024 (0.000) | 0.126 ± 0.029 (0.000) | 7.485 ± 0.722 (0.005) | 0.207 ± 0.015 (0.001) | 0.279 ± 0.093 (0.001) |
| random | 0.500 ± 0.000 (0.000) | 0.017 ± 0.003 (0.000) | 1.000 ± 0.000 (0.000) | 0.017 ± 0.003 (0.000) | 1.000 ± 0.000 (0.000) |

PR-AUC lift per fold (mean over seeds), and its mean ± std across folds:

| Model | Test block 0 | Test block 1 | Test block 2 | Test block 3 | Test block 4 | Mean ± std |
|---|---|---|---|---|---|---|
| *positive rate* | 1.22% | 1.97% | 1.75% | 1.84% | 1.55% | |
| GNN (current training) | 9.49 | 9.90 | 10.24 | 11.61 | 11.73 | 10.60 ± 1.02 |
| GNN (dense training) | 9.70 | 10.70 | 10.50 | 12.38 | 12.58 | 11.17 ± 1.25 |
| trained without message edges | 9.70 | 10.29 | 10.55 | 12.01 | 12.17 | 10.94 ± 1.09 |
| logistic baseline | 8.18 | 8.55 | 8.29 | 9.47 | 9.69 | 8.83 ± 0.69 |
| soma distance only | 1.50 | 1.35 | 1.38 | 1.37 | 1.44 | 1.41 ± 0.06 |
| axon length only | 6.41 | 7.43 | 7.29 | 8.18 | 8.12 | 7.49 ± 0.72 |
| random | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 ± 0.00 |

Paired PR-AUC differences, same fold and seed. 'Unseen' leaves out fold 2, whose test block was scored in the single-split run.

| Comparison | All 5 folds: mean ± std over folds (std over seeds) | First better | 4 unseen folds | First better | Conclusion changes? | Changes on lift? |
|---|---|---|---|---|---|---|
| GNN (dense training) − trained without message edges | +0.004 ± 0.004 (0.003) | 3 of 5 | +0.005 ± 0.004 (0.003) | 3 of 4 | no | no |
| GNN (dense training) − logistic baseline | +0.040 ± 0.013 (0.003) | 5 of 5 | +0.040 ± 0.015 (0.003) | 4 of 4 | no | no |
| GNN (dense training) − soma distance only | +0.164 ± 0.039 (0.003) | 5 of 5 | +0.165 ± 0.045 (0.004) | 4 of 4 | no | no |
| GNN (dense training) − GNN (current training) | +0.010 ± 0.006 (0.002) | 5 of 5 | +0.011 ± 0.006 (0.002) | 4 of 4 | no | no |
| trained without message edges − logistic baseline | +0.036 ± 0.010 (0.002) | 5 of 5 | +0.035 ± 0.012 (0.002) | 4 of 4 | no | no |

Raw and lift differences flag a changed conclusion differently for: none.

What the table supports:
- **The GNN beats the logistic baseline in all 5 folds**: +0.040 PR-AUC for dense training, 5 of 5 folds; lift 11.2 against 8.8.
- **Soma distance alone is close to random** (lift 1.4), because every candidate pair is already within 100 um. The GNN's +0.164 over it shows how little the candidate filter leaves for distance to explain.
- **Dense training beats the current training** by +0.010 PR-AUC, 5 of 5 folds. Training at the density used at evaluation helps a little.
- **Message passing over known nearby synapses adds almost nothing.** The GNN's message edges are half the known synapses in the region, not the Euclidean candidate edges; the Euclidean graph only decides which pairs are scored and drawn as negatives. Dense minus no-message is +0.004 ± 0.004 across folds, better in 3 of 5 folds (equal lift in block 0, slightly lower in block 2), about the size of the seed-to-seed spread (0.003). Most of the GNN's gain over the baseline comes from training a nonlinear model on node features, not from passing messages over known synapses. Message passing over a different graph (for example every ADP edge) was not tested.
- **Leaving out block 2 changes no conclusion**, on raw PR-AUC or on lift.
- **Lift still varies by region.** It rises from block 0 to block 4 for every learned model (dense: 9.7 to 12.6), after dividing out the positive rate, so some test regions are easier than others.

GPU for each run (from SLURM records; the six runs first placed on GTX 1080 Ti nodes crashed and were rerun, their partial logs kept in `outputs/block_split/cv_failed_7174640/`):

| Task | Fold | Seed | SLURM job | Node | GPU | Wall time |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 7174640_0 | jaguar02 | A16 | 11:34 |
| 1 | 0 | 1 | 7174640_1 | jaguar05 | Quadro RTX 4000 | 12:54 |
| 2 | 0 | 2 | 7174684_2 | adriatic01 | Quadro RTX 4000 | 16:21 |
| 3 | 1 | 0 | 7174689_3 | jaguar02 | A16 | 9:08 |
| 4 | 1 | 1 | 7174689_4 | jaguar05 | Quadro RTX 4000 | 15:08 |
| 5 | 1 | 2 | 7174689_5 | jaguar02 | A16 | 9:28 |
| 6 | 2 | 0 | 7174689_6 | jaguar05 | Quadro RTX 4000 | 11:25 |
| 7 | 2 | 1 | 7174689_7 | jaguar02 | A16 | 9:11 |
| 8 | 2 | 2 | 7174640_8 | adriatic01 | Quadro RTX 4000 | 10:34 |
| 9 | 3 | 0 | 7174640_9 | adriatic01 | Quadro RTX 4000 | 11:35 |
| 10 | 3 | 1 | 7174640_10 | adriatic01 | Quadro RTX 4000 | 11:50 |
| 11 | 3 | 2 | 7174640_11 | adriatic01 | Quadro RTX 4000 | 14:15 |
| 12 | 4 | 0 | 7174640_12 | adriatic01 | Quadro RTX 4000 | 12:44 |
| 13 | 4 | 1 | 7174640_13 | adriatic01 | Quadro RTX 4000 | 10:22 |
| 14 | 4 | 2 | 7174640_14 | jaguar02 | A16 | 9:02 |

## ADP model (option ii): code versions
The ADP runs (`synapse_gnn/adp_cv.py`) record the commit they ran on, the merge of `fix/adp-cv` into `fix/spatial-split`. Their Euclidean rows do not retrain: they re-score the cap-150 checkpoints trained at `adb40ae`. Before using them, every run re-scores each checkpoint on all test rows and stops unless its PR-AUC is within 0.002 of the value recorded at `adb40ae` (GPU sums are not bit-reproducible), and the refitted logistic baseline within 1e-6. Tests shift each recorded value just past its tolerance and expect the run to stop.

## Single-split test metrics
This run picked its checkpoint on balanced val ROC-AUC. Later runs use real-rate val PR-AUC, so reproduce it at its own commit.

Commit `c6db497`, job 7173621: `sbatch scripts/train_full.slurm`. One seed, one test block. Training took 250 s (whole job 5 min 11 s). Epoch 26 of 36 was chosen (highest val ROC-AUC, 0.867); training stopped after 10 epochs without improvement.

| Model | Real-rate ROC-AUC | Real-rate PR-AUC | Balanced ROC-AUC | Balanced PR-AUC | Precision at val threshold | Recall at val threshold | Precision at best F1 | Recall at best F1 |
|---|---|---|---|---|---|---|---|---|
| GNN | 0.828 | 0.174 | 0.827 | 0.836 | 0.268 | 0.293 | 0.259 | 0.306 |
| GNN, no message edges | 0.828 | 0.183 | 0.828 | 0.837 | 0.281 | 0.281 | 0.269 | 0.298 |
| logistic baseline | 0.804 | 0.145 | 0.803 | 0.815 | 0.267 | 0.250 | 0.249 | 0.280 |
| random | 0.500 | 0.017 | 0.500 | 0.500 | 0.017 | 1.000 | 0.017 | 1.000 |
| legacy protocol (direction-asymmetric) | - | - | 0.838 | 0.850 | - | - | - | - |

Real rate: all 2,675,824 test candidate pairs, 46,708 of them synapses. The best-F1 threshold is picked on test, so it is optimistic; the val threshold is the fair one. The random row flags every pair. The legacy protocol scores balanced samples only and has no val threshold.

- The GNN beats the logistic baseline by a small margin.
- Message edges (half the known synapses, not the Euclidean candidates) do not help on this test block: the same trained model scores as well without them.
- The old run in `evals_PT_Pipeline_EUC` reported 0.918 ROC-AUC and 0.928 PR-AUC. The legacy row is the closest comparison, but the drop has several causes (no leak, val-chosen checkpoint, deduplicated positives limited to candidates), not separated here.

## Split
Built at commit `df85e2d` by `sbatch scripts/split_full.slurm` (job 7173413) with `synapse_gnn/config_full.json`, into `outputs/block_split/full_euc_soma/splits`. Numbers below come from `scripts/verify_split.py`, which shares no code with the split.

5 slabs along the x axis: train 0, 1, 4; test 2; val 3. A neuron is kept only if its centroid and its soma are both in the same split's region and at least 25 um from any boundary between two splits. 10,990 of 70,564 neurons were dropped.

| Split | Neurons | Synapse pairs | Candidate pairs | Synapse rate |
|---|---|---|---|---|
| train | 38,725 | 172,459 | 11,074,244 | 1.557% |
| val | 10,582 | 48,698 | 2,647,845 | 1.839% |
| test | 10,267 | 46,708 | 2,675,824 | 1.746% |

| Pair | Shared neurons / synapse pairs / candidate pairs | Min centroid distance | Min soma distance |
|---|---|---|---|
| train / val | 0 / 0 / 0 | 51.86 um | 51.13 um |
| train / test | 0 / 0 / 0 | 51.76 um | 52.52 um |
| val / test | 0 / 0 / 0 | 51.67 um | 51.21 um |

An earlier version (`outputs/block_split/full_euc/splits`) applied the buffer to centroids only. Its closest train and val somas were 0.15 um apart, so it fails the current verifier. It is kept for reference and must not be used for results.

## Limitations
- **Duplicate cells.** 208 pairs of neuron IDs (416 neurons) have somas within 1 um of each other. A soma is about 10 um wide, so each pair is probably one cell stored under two IDs. They were measured, not merged or dropped (`scripts/duplicate_cells.py`). No pair spans two splits. The other 58 pairs lost at least one copy to the buffer. A synapse may be recorded under only one of the two IDs, so the other copy can look like a false negative.

  | Split | Duplicate pairs | Neurons involved | Synapse pairs touching one | Candidate pairs touching one |
  |---|---|---|---|---|
  | train | 109 | 218 | 5,247 (3.04%) | 143,913 (1.30%) |
  | val | 37 | 74 | 695 (1.43%) | 38,850 (1.47%) |
  | test | 4 | 8 | 27 (0.06%) | 5,132 (0.19%) |

- **Distance is not tissue separation.** Centroids and somas are at least 50 um apart between splits, but axons and dendrites reach much further, so branches from different splits can share tissue.
- **Only 34% of synapse pairs are evaluated.** The candidate graph links somas within 100 um. The other 66% of synapse pairs are longer than that and are out of scope.
- **Labels may be incomplete.** A real synapse missing from the data counts as a negative.
- **One test block (single-split run only).** The cross-validation repeats it over all five blocks.
- **Folds are not independent.** Each block is in the training set of three folds, so the std over folds is a spread, not a confidence interval.
- **Block 2 was looked at before the CV.** Nothing was tuned on its scores, but its single-split result prompted the dense variant. The report shows every comparison without it; no conclusion changes.
- **Precision and PR-AUC depend on the positive rate** (1.22% to 1.97% across test blocks). Compare folds with lift; precision at the val threshold is shown raw and is not comparable across folds.
- **Some runs hit the 50-epoch cap.** 10 of 45 trained models stopped at the cap, 7 of them dense, with their best epoch at 42 to 50, so they may still have been improving. This would understate dense training most.
- **Two GPU types.** 5 runs used an A16 and 10 a Quadro RTX 4000. Within a fold, lift on the A16 runs differed from the fold mean by -0.04 (current), -0.04 (dense) and +0.03 (no message edges), against a seed-to-seed spread of 0.11 to 0.16. GPU type is mixed up with seed (the A16 runs are seed 0 in folds 0 and 1, seed 2 in folds 1 and 4, seed 1 in fold 2; fold 3 ran only on the RTX 4000), so a small effect cannot be ruled out.
- **The GNN sees more than the baseline.** It gets half the known synapses in the region as message edges (the Euclidean candidate edges are never message edges). Compare the baseline with the "GNN, no message edges" row.
- **Message graph density differs.** The single-split run trains with 0.25 message edges per neuron but is evaluated with 2.27, about 9x more. The "dense" training variant in the cross-validation fixes this (2.23 per neuron).
- **The chosen epoch is partly noise.** In the single-split run, val ROC-AUC moved by 0.004 on average from one epoch to the next (up to 0.013), and balanced val PR-AUC by 0.005 (up to 0.014). From epoch 14 on, both had a standard deviation of about 0.004, with no clear trend. Part of this is the random val sample; later runs validate on a fixed set of all val candidate pairs.
- **Noisy negatives in GNN training.** Every GNN (Euclidean and ADP) draws its training negatives uniformly from the train candidates, without removing known synapses or the current step's message edges, so about 1.6% of them are real synapses (label noise; measured shares in the ADP section). Scoring is not affected: every scored pair keeps its true label. The noise is expected to lower the GNN scores, not raise them. The baselines exclude known synapses from their negatives.

## Future work
- **Clean training negatives in both models.** Draw negatives only from candidates that are not known synapses, in the Euclidean and the ADP GNN alike (changing one only would confound the ADP comparison). Needs retraining both.
- **ADP edges as the message graph (option i).** Pass messages over every ADP edge inside a split, instead of over known synapses. Not run: a train split has 40 to 61 million directed ADP edges (about 1,000 to 1,600 per neuron, against 2 to 3 synapse messages), so the second GraphConv layer alone would hold about 61M x 64 floats = 16 GB of messages before backpropagation. That needs a 40 GB or larger GPU (A40, A100, H100) or neighbour sampling, which would change training.
