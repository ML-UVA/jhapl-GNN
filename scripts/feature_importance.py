"""Permutation feature importance for the dense Euclidean GNN (cap-150 checkpoints).

For one fold and seed: re-score the dense checkpoint on every test candidate pair exactly as
cv.run did (two folds, both directions, never while a pair is a message edge), check that the
PR-AUC matches the recorded one, then for each input feature shuffle that one column among
the test neurons only and score again. Importance = drop in real-rate PR-AUC. Every other
column, every non-test neuron, the message edges and the scored rows stay unchanged.

    python scripts/feature_importance.py run    --config C --fold F --seed S --out DIR
    python scripts/feature_importance.py report --config C --out DIR
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from synapse_gnn import cv
from synapse_gnn.adp_cv import RESCORE_TOLERANCE
from synapse_gnn.data import spatial_split
from synapse_gnn.evaluation.scoring import assign_folds, build_rows, score_gnn
from synapse_gnn.models.gnn import SynapsePredictor
from synapse_gnn.training.train_engine import EVAL_SEED, checkpoint_path

FEATURES = ["soma volume", "axon length", "basal dendrite length", "apical dendrite length",
            "max axon reach", "max dendrite reach", "spine count", "total spine volume"]
REPEATS = 3  # permutations per feature; their mean is the run's drop


def permute_test_neurons(x, test_mask, col, generator):
    """A copy of x with column col shuffled among the test neurons; everything else untouched."""
    x = x.clone()
    idx = torch.nonzero(test_mask, as_tuple=True)[0]
    x[idx, col] = x[idx[torch.randperm(idx.numel(), generator=generator)], col]
    return x


def run(config, fold, seed, out_dir, device):
    out = os.path.join(out_dir, f"fold{fold}_seed{seed}.json")
    assert not os.path.exists(out), f"{out} exists; results are never overwritten"
    os.makedirs(out_dir, exist_ok=True)
    cols = config["architecture"]["selected_features"]
    assert len(cols) == len(FEATURES), f"expected {len(FEATURES)} features, config selects {cols}"

    splits = spatial_split.load_splits(cv.fold_config(config, fold))
    test = splits["test"]
    pairs, labels = build_rows(test)
    pair_fold = assign_folds(labels, EVAL_SEED)
    y = labels.numpy().astype(int)

    model = SynapsePredictor(len(cols), config["architecture"]["hidden_dim"], use_edge_weights=False).to(device)
    path = checkpoint_path(splits["train"], cv.fold_config(config, fold, seed, "dense"))
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))

    with open(os.path.join(config["cv"]["out_dir"], f"fold{fold}", f"seed{seed}", "result.json")) as f:
        recorded = json.load(f)
    assert recorded["test_rows_sha256"] == cv.rows_digest(pairs, labels, pair_fold), "test rows differ from the run"
    base = float(average_precision_score(y, score_gnn(model, test, pairs, pair_fold, cols, device)))
    recorded_pr_auc = recorded["metrics"][cv.NAMES["dense"]]["pr_auc"]
    assert abs(base - recorded_pr_auc) < RESCORE_TOLERANCE, \
        f"re-scored dense checkpoint does not match its recorded PR-AUC: {base} vs {recorded_pr_auc}"

    drops = {}
    for j, name in enumerate(FEATURES):
        drops[name] = []
        for r in range(REPEATS):
            g = torch.Generator().manual_seed(10_000 * fold + 1_000 * seed + 10 * j + r)
            shuffled = copy.copy(test)
            shuffled.x = permute_test_neurons(test.x, test.node_mask, cols[j], g)
            pr = float(average_precision_score(y, score_gnn(model, shuffled, pairs, pair_fold, cols, device)))
            drops[name].append(base - pr)
        print(f"{name:<24} drop {np.mean(drops[name]):+.4f}")

    result = {"fold": fold, "seed": seed, "commit": cv.git_state(), "checkpoint": path,
              "test_rows_sha256": recorded["test_rows_sha256"], "positive_rate": float(y.mean()),
              "base_pr_auc": base, "recorded_pr_auc": recorded_pr_auc, "repeats": REPEATS, "drops": drops}
    with open(out, "x") as f:
        json.dump(result, f, indent=2)


def report(config, out_dir):
    """Drop per feature: mean ± std over folds (std over seeds), from each run's mean over repeats."""
    folds, seeds = range(config["spatial_split"]["num_blocks"]), config["cv"]["seeds"]
    results = [[json.load(open(os.path.join(out_dir, f"fold{f}_seed{s}.json"))) for s in seeds] for f in folds]
    commits = {r["commit"] for row in results for r in row}
    assert len(commits) == 1 and "dirty" not in next(iter(commits)), f"runs come from different code: {commits}"
    for row in results:
        assert len({r["test_rows_sha256"] for r in row}) == 1, "seeds of one fold scored different rows"

    grid = {name: np.array([[np.mean(r["drops"][name]) for r in row] for row in results]) for name in FEATURES}
    base = np.array([[r["base_pr_auc"] for r in row] for row in results])
    order = sorted(FEATURES, key=lambda name: -grid[name].mean())
    k = len(results)
    lines = [f"Runs on commit `{next(iter(commits))[:7]}`, dense Euclidean GNN (cap-150 checkpoints), {k} folds x "
             f"{len(seeds)} seeds x {REPEATS} permutations per feature. Drop = PR-AUC on all test candidate pairs "
             "minus PR-AUC with that feature shuffled among test neurons. Cells: mean ± std over folds "
             "(std over seeds); per fold: mean over seeds.", "",
             f"Unshuffled PR-AUC: {base.mean():.3f} ± {base.mean(axis=1).std(ddof=1):.3f}.", "",
             "| Feature | PR-AUC drop | Drop / PR-AUC | " + " | ".join(f"Test block {f}" for f in folds)
             + " | Folds where it is the largest drop |", "|---" * (k + 4) + "|"]
    largest = np.argmax(np.stack([grid[name].mean(axis=1) for name in FEATURES]), axis=0)
    for name in order:
        mean, over_folds, over_seeds = cv.spread(grid[name])
        relative = (grid[name] / base).mean()
        wins = int((largest == FEATURES.index(name)).sum())
        lines.append(f"| {name} | {mean:+.4f} ± {over_folds:.4f} ({over_seeds:.4f}) | {relative:.1%} | "
                     + " | ".join(f"{v:+.4f}" for v in grid[name].mean(axis=1)) + f" | {wins} of {k} |")
    top, second = order[0], order[1]
    lines += ["", f"Largest: {top} ({grid[top].mean():+.4f}), {grid[top].mean() / grid[second].mean():.1f}x the "
              f"second, {second} ({grid[second].mean():+.4f})."]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "feature_importance_table.md"), "x") as f:
        f.write(text)
    print(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        config = json.load(f)
    if args.stage == "run":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Commit {cv.git_state()}, device {device}")
        run(config, args.fold, args.seed, args.out, device)
    else:
        report(config, args.out)


if __name__ == "__main__":
    main()
