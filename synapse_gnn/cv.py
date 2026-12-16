"""5-fold blocked cross-validation: each slab is the test set once, the next slab is val.

    python -m synapse_gnn.cv split  --fold F            build and check one fold's split
    python -m synapse_gnn.cv run    --fold F --seed S   train and score every model
    python -m synapse_gnn.cv report                     table over all folds and seeds

Within a fold, every model and seed is scored on the same test rows.
"""
import argparse
import copy
import hashlib
import json
import os
import subprocess

import numpy as np
import torch

from synapse_gnn.data import spatial_split
from synapse_gnn.evaluation import all_candidates as ac
from synapse_gnn.evaluation.scoring import assign_folds, build_rows, score_gnn
from synapse_gnn.models.gnn import SynapsePredictor
from synapse_gnn.training.train_engine import EVAL_SEED, VARIANTS, run_training
from synapse_gnn.utils import require_empty, seed_everything

AXON_LENGTH_COL = 1
NAMES = {"sampled": "GNN (current training)", "dense": "GNN (dense training)",
         "no_messages": "trained without message edges"}
MODELS = [*NAMES.values(), "logistic baseline", "soma distance only", "axon length only", "random"]
METRICS = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC (within fold only)", "lift": "PR-AUC lift",
           "precision": "Precision @ val threshold", "recall": "Recall @ val threshold"}
COMPARISONS = [("GNN (dense training)", "trained without message edges"),
               ("GNN (dense training)", "logistic baseline"),
               ("GNN (dense training)", "soma distance only"),
               ("GNN (dense training)", "GNN (current training)"),
               ("trained without message edges", "logistic baseline")]


def fold_config(config, fold, seed=None, variant=None):
    """The base config with this fold's blocks and folders."""
    c = copy.deepcopy(config)
    k = c["spatial_split"]["num_blocks"]
    assert 0 <= fold < k, f"fold must be 0..{k - 1}"
    c["spatial_split"].update(test_block=fold, val_block=(fold + 1) % k)
    root = os.path.join(c["cv"]["out_dir"], f"fold{fold}")
    c["paths"]["split_dir"] = os.path.join(root, "splits")
    if variant is not None:
        c["seed"] = seed
        c["training"]["variant"] = variant
        c["paths"]["model_out"] = os.path.join(root, f"seed{seed}", variant)
    return c


# Files that change what a run computes. Docs (README.md, RESULTS.md) are left out, so editing them
# does not mark runs dirty; the repo-root config.py is not used by the package and is left out too.
CODE_PATHS = (":(glob)synapse_gnn/**/*.py", ":(glob)synapse_gnn/**/*.json",
              ":(glob)scripts/*.py", ":(glob)scripts/*.slurm")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_state(root=REPO_ROOT):
    """Commit hash, with '-dirty' if any tracked code or config file differs from it."""
    def git(*args):
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "-uno", "--", *CODE_PATHS) else "")


def rows_digest(pairs, labels, fold):
    """Identifies the scored rows, so the report can prove every run used the same ones."""
    h = hashlib.sha256()
    for t in (pairs, labels, fold):
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def run(config, fold, seed, device):
    out = os.path.join(config["cv"]["out_dir"], f"fold{fold}", f"seed{seed}")
    require_empty(out)
    splits = spatial_split.load_splits(fold_config(config, fold))
    cols = config["architecture"]["selected_features"]
    rows = {}
    for name in ("val", "test"):
        pairs, labels = build_rows(splits[name])
        rows[name] = (pairs, labels, assign_folds(labels, EVAL_SEED))
    scores = {"val": {}, "test": {}}
    training = {}

    for variant in VARIANTS:
        cfg = fold_config(config, fold, seed, variant)
        os.makedirs(cfg["paths"]["model_out"])
        seed_everything(seed)  # every variant starts from the same weights
        model = SynapsePredictor(len(cols), cfg["architecture"]["hidden_dim"], use_edge_weights=False).to(device)
        path = run_training(model, splits["train"], splits["val"], cfg, device)
        with open(os.path.join(cfg["paths"]["model_out"], "training_summary.json")) as f:
            training[NAMES[variant]] = json.load(f)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        for name, (pairs, _, pair_fold) in rows.items():
            scores[name][NAMES[variant]] = score_gnn(model, splits[name], pairs, pair_fold, cols, device,
                                                     use_messages=variant != "no_messages")

    for label, features in (("logistic baseline", ac.node_features(cols)),
                            ("soma distance only", ac.soma_distance),
                            ("axon length only", ac.node_features([AXON_LENGTH_COL]))):
        clf = ac.fit_baseline(splits["train"], features, config["baseline"]["max_train_pairs"], seed)
        for name, (pairs, _, _) in rows.items():
            scores[name][label] = ac.score_baseline(clf, splits[name], pairs, features)
    for name, (pairs, _, _) in rows.items():
        scores[name]["random"] = np.zeros(pairs.size(1))

    y = {name: r[1].numpy().astype(int) for name, r in rows.items()}
    metrics = {}
    for m in MODELS:
        threshold = ac.best_f1_point(y["val"], scores["val"][m])["threshold"]
        metrics[m] = {**ac.ranking_metrics(y["test"], scores["test"][m]),
                      **ac.at_threshold(y["test"], scores["test"][m], threshold)}
    result = {"fold": fold, "seed": seed, "commit": git_state(), "test_rows_sha256": rows_digest(*rows["test"]),
              "training": training, "metrics": metrics}
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    for m in MODELS:
        print(f"{m:<32} ROC-AUC {metrics[m]['roc_auc']:.3f}  PR-AUC {metrics[m]['pr_auc']:.3f}")


# ---------------------------------------------------------------- report
def spread(values):
    """values [folds, seeds] -> mean, std over folds (of seed means), std over seeds (within a fold)."""
    values = np.asarray(values, dtype=float)
    return (values.mean(), values.mean(axis=1).std(ddof=1), np.sqrt(values.var(axis=1, ddof=1).mean()))


def positive_rate(result):
    """The test fold's share of positives. Every model in a run scores the same rows."""
    counts = {(m["rows"], m["positives"]) for m in result["metrics"].values()}
    assert len(counts) == 1, f"models scored different rows: {counts}"
    rows, positives = counts.pop()
    return positives / rows


def lift(result, model):
    """PR-AUC divided by the positive rate: 1 is random. PR-AUC alone rises with the positive
    rate, which differs between test blocks, so only lift is compared across folds."""
    return result["metrics"][model]["pr_auc"] / positive_rate(result)


def compare(diff, seen_block):
    """diff [folds, seeds] of paired differences. Summarizes all folds and the folds whose
    test block was never looked at, and flags a conclusion that changes between the two:
    the sign of the mean flips, or the first model stops winning in every fold."""
    diff = np.asarray(diff, dtype=float)
    unseen = diff[[f for f in range(len(diff)) if f != seen_block]]
    assert len(unseen) == len(diff) - 1, f"seen block {seen_block} is not a fold"
    wins_all, wins_unseen = (int((d.mean(axis=1) > 0).sum()) for d in (diff, unseen))
    changes = (np.sign(diff.mean()) != np.sign(unseen.mean())
               or (wins_all in (0, len(diff))) != (wins_unseen in (0, len(unseen))))
    return {"all": spread(diff), "unseen": spread(unseen), "wins_all": wins_all, "wins_unseen": wins_unseen,
            "changes": bool(changes)}


def load_results(config):
    """results[fold][seed]. Fails unless every run exists, on one clean commit and the same rows."""
    folds, seeds = range(config["spatial_split"]["num_blocks"]), config["cv"]["seeds"]
    results = []
    for fold in folds:
        row = []
        for seed in seeds:
            with open(os.path.join(config["cv"]["out_dir"], f"fold{fold}", f"seed{seed}", "result.json")) as f:
                row.append(json.load(f))
        assert len({r["test_rows_sha256"] for r in row}) == 1, f"fold {fold}: seeds used different test rows"
        results.append(row)
    commits = {r["commit"] for row in results for r in row}
    assert len(commits) == 1 and "dirty" not in next(iter(commits)), f"runs come from different code: {commits}"
    return results


def report(config):
    results = load_results(config)

    def grid(model, metric):
        if metric == "lift":
            return [[lift(r, model) for r in row] for row in results]
        return [[r["metrics"][model][metric] for r in row] for row in results]

    lines = [f"Runs on commit `{results[0][0]['commit'][:7]}`, {len(results)} folds x {len(results[0])} seeds. "
             "Cells: mean ± std over folds (std over seeds). PR-AUC depends on each test block's positive "
             "rate, so compare across folds with lift (PR-AUC / positive rate; random = 1).", "",
             "| Model | " + " | ".join(METRICS.values()) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for m in MODELS:
        cells = ["{:.3f} ± {:.3f} ({:.3f})".format(*spread(grid(m, k))) for k in METRICS]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    lines += ["", "PR-AUC lift per fold (mean over seeds), with lift and ROC-AUC mean ± std across folds:", "",
              "| Model | " + " | ".join(f"Test block {f}" for f in range(len(results)))
              + " | Lift mean ± std | ROC-AUC mean ± std |",
              "|---" * (len(results) + 3) + "|",
              "| *positive rate* | " + " | ".join(f"{positive_rate(row[0]):.2%}" for row in results) + " | | |"]
    for m in MODELS:
        per_fold = np.mean(grid(m, "lift"), axis=1)
        roc = np.mean(grid(m, "roc_auc"), axis=1)
        lines.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in per_fold)
                     + f" | {per_fold.mean():.2f} ± {per_fold.std(ddof=1):.2f}"
                     + f" | {roc.mean():.3f} ± {roc.std(ddof=1):.3f} |")

    seen = config["cv"]["seen_test_block"]
    k = len(results)
    lines += ["", f"Paired PR-AUC differences, same fold and seed. 'Unseen' leaves out fold {seen}, whose "
              "test block was scored in the single-split run.", "",
              f"| Comparison | All {k} folds: mean ± std over folds (std over seeds) | First better | "
              f"{k - 1} unseen folds | First better | Conclusion changes? | Changes on lift? |", "|---" * 7 + "|"]
    disagree = []
    for a, b in COMPARISONS:
        c = compare(np.array(grid(a, "pr_auc")) - np.array(grid(b, "pr_auc")), seen)
        on_lift = compare(np.array(grid(a, "lift")) - np.array(grid(b, "lift")), seen)["changes"]
        if on_lift != c["changes"]:
            disagree.append(f"{a} − {b}")
        lines.append("| {} − {} | {:+.3f} ± {:.3f} ({:.3f}) | {} of {} | {:+.3f} ± {:.3f} ({:.3f}) | {} of {} | {} | {} |"
                     .format(a, b, *c["all"], c["wins_all"], k, *c["unseen"], c["wins_unseen"], k - 1,
                             "**YES**" if c["changes"] else "no", "**YES**" if on_lift else "no"))
    lines += ["", "Raw and lift differences flag a changed conclusion differently for: "
              + (", ".join(disagree) if disagree else "none.")]
    text = "\n".join(lines) + "\n"
    path = os.path.join(config["cv"]["out_dir"], "cv_table.md")
    with open(path, "x") as f:  # "x" fails if the file exists
        f.write(text)
    print(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["split", "run", "report"])
    ap.add_argument("--config", default="synapse_gnn/config_full.json")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    with open(args.config) as f:
        config = json.load(f)
    if args.stage == "split":
        spatial_split.generate_spatial_masks_and_stitch(fold_config(config, args.fold))
    elif args.stage == "run":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Commit {git_state()}, device {device}")
        run(config, args.fold, args.seed, device)
    else:
        report(config)


if __name__ == "__main__":
    main()
