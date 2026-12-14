# Results: leak-free block split

## Test metrics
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
- Message edges do not help on this test block: the same trained model scores as well without them.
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
- **One test block.** There is no error bar until the run is repeated with other test blocks.
- **The GNN sees more than the baseline.** It gets half the known synapses in the region as message edges. Compare the baseline with the "GNN, no message edges" row.
- **Message graph density differs.** Training samples 8,000 of 70,564 neurons per step; the real-rate evaluation uses the whole region, so each neuron has more message edges than in training.
