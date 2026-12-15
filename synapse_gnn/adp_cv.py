"""ADP through the same 5-fold blocked protocol as the Euclidean models (option ii).

    python -m synapse_gnn.adp_cv prep                     adp_data.pkl -> one value per unordered pair
    python -m synapse_gnn.adp_cv run --fold F --seed S    train the ADP models, score every row model
    python -m synapse_gnn.adp_cv report                   lift table and paired differences

Same splits, folds, seeds, checkpoint selection (val PR-AUC), two-fold scoring and max over
both directions as synapse_gnn.cv. Every model is scored on the same rows: the test candidate
pairs that also have an ADP value ("shared" pairs). The Euclidean rows reuse the cap-150
checkpoints, re-scored with the original two folds and checked against their recorded PR-AUC.
"""
import argparse
import hashlib
import json
import os
import pickle

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from synapse_gnn import cv
from synapse_gnn.data import adp, spatial_split
from synapse_gnn.evaluation import all_candidates as ac
from synapse_gnn.evaluation.scoring import assign_folds, build_rows, score_gnn, score_gnn_adp
from synapse_gnn.models.gnn import SynapsePredictor
from synapse_gnn.training.train_engine import EVAL_SEED, adp_rows, checkpoint_path, run_training
from synapse_gnn.utils import require_empty, seed_everything

EUC_GNN, EUC_NO_MSG = "Euclidean GNN (dense)", "Euclidean no-message"
ADP_GNN, ADP_DECODER, ADP_VALUE = "ADP GNN", "ADP decoder-only", "ADP value alone"
MODELS = [EUC_GNN, EUC_NO_MSG, ADP_GNN, ADP_DECODER, ADP_VALUE, "logistic baseline", "random"]
ADP_NAMES = {"adp": ADP_GNN, "adp_no_messages": ADP_DECODER}
COMPARISONS = [(ADP_GNN, EUC_GNN),        # ADP information, same message edges
               (ADP_GNN, ADP_DECODER),    # ADP-weighted messages
               (ADP_DECODER, ADP_VALUE)]  # does the model add anything beyond the raw value
RESCORE_TOLERANCE = 2e-3  # GPU scatter sums are not bit-reproducible
BASELINE_TOLERANCE = 1e-6  # sklearn on CPU with a fixed seed: must reproduce exactly


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def prep(config):
    a = config["adp"]
    if os.path.exists(a["table"]):
        raise FileExistsError(f"{a['table']} already exists. Point adp.table at a new file.")
    with open(a["node_ids"]) as f:
        node_ids = json.load(f)
    with open(a["source"], "rb") as f:
        adp_dict = pickle.load(f)
    entries = sum(len(v) for v in adp_dict.values())
    keys, values = adp.build_table(adp_dict, node_ids)
    table = {"keys": keys, "values": values, "n": len(node_ids), "directed_entries": entries,
             "source": a["source"], "source_sha256": sha256(a["source"]), "node_ids": a["node_ids"]}
    os.makedirs(os.path.dirname(a["table"]) or ".", exist_ok=True)
    torch.save(table, a["table"])
    print(f"{entries:,} directed ADP entries -> {keys.numel():,} unordered pairs, saved to {a['table']}")


def load_table(config, n):
    table = torch.load(config["adp"]["table"], weights_only=False)
    assert table["n"] == n, f"ADP table was built for {table['n']} neurons, the split has {n}"
    assert torch.all(table["keys"][1:] > table["keys"][:-1]), "ADP table keys must be sorted and unique"
    return table["keys"], table["values"]


def run(config, fold, seed, device):
    a = config["adp"]
    out = os.path.join(a["out_dir"], f"fold{fold}", f"seed{seed}")
    require_empty(out)
    splits = spatial_split.load_splits(cv.fold_config(config, fold))
    n = splits["train"].x.size(0)
    keys, values = load_table(config, n)
    log_max = adp.train_log_max(keys, values, splits["train"].node_mask, n)
    inputs = {name: adp.prepare_split(d, keys, values, log_max) for name, d in splits.items()}
    cols = config["architecture"]["selected_features"]
    hidden = config["architecture"]["hidden_dim"]

    pairs, labels = build_rows(splits["test"])
    pair_fold = assign_folds(labels, EVAL_SEED)
    rows, row_s = adp_rows(inputs["test"], splits["test"], pairs)
    y_all, y = labels.numpy().astype(int), labels[rows].numpy().astype(int)
    scores, checks, training = {}, {}, {}

    # Euclidean rows: the cap-150 checkpoints, scored exactly as in cv.run, then cut to the shared rows.
    with open(os.path.join(config["cv"]["out_dir"], f"fold{fold}", f"seed{seed}", "result.json")) as f:
        recorded = json.load(f)
    for variant, name in (("dense", EUC_GNN), ("no_messages", EUC_NO_MSG)):
        model = SynapsePredictor(len(cols), hidden, use_edge_weights=False).to(device)
        path = checkpoint_path(splits["train"], cv.fold_config(config, fold, seed, variant))
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        full = score_gnn(model, splits["test"], pairs, pair_fold, cols, device, use_messages=variant != "no_messages")
        checks[name] = {"checkpoint": path, "recorded_pr_auc": recorded["metrics"][cv.NAMES[variant]]["pr_auc"],
                        "rescored_pr_auc": float(average_precision_score(y_all, full))}
        assert abs(checks[name]["rescored_pr_auc"] - checks[name]["recorded_pr_auc"]) < RESCORE_TOLERANCE, \
            f"{name}: re-scored checkpoint does not match its recorded PR-AUC: {checks[name]}"
        scores[name] = full[rows.numpy()]

    features = ac.node_features(cols)
    clf = ac.fit_baseline(splits["train"], features, config["baseline"]["max_train_pairs"], seed)
    full = ac.score_baseline(clf, splits["test"], pairs, features)
    checks["logistic baseline"] = {"recorded_pr_auc": recorded["metrics"]["logistic baseline"]["pr_auc"],
                                   "rescored_pr_auc": float(average_precision_score(y_all, full))}
    assert abs(checks["logistic baseline"]["rescored_pr_auc"] - checks["logistic baseline"]["recorded_pr_auc"]) \
        < BASELINE_TOLERANCE, f"logistic baseline: re-scored PR-AUC does not match its recorded value: {checks}"
    scores["logistic baseline"] = full[rows.numpy()]

    for variant, name in ADP_NAMES.items():
        cfg = cv.fold_config(config, fold, seed, variant)
        cfg["paths"]["model_out"] = os.path.join(out, variant)
        os.makedirs(cfg["paths"]["model_out"])
        seed_everything(seed)  # both ADP models start from the same weights
        model = SynapsePredictor(len(cols), hidden, use_edge_weights=True).to(device)
        path = run_training(model, splits["train"], splits["val"], cfg, device, adp=inputs)
        with open(os.path.join(cfg["paths"]["model_out"], "training_summary.json")) as f:
            training[name] = json.load(f)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        scores[name] = score_gnn_adp(model, splits["test"], pairs, pair_fold, rows, cols, device,
                                     variant == "adp", inputs["test"].msg_weight, row_s)
    scores[ADP_VALUE] = row_s.numpy()  # s is monotone in ADP, so it ranks pairs exactly like ADP
    scores["random"] = np.zeros(int(rows.sum()))

    result = {"fold": fold, "seed": seed, "commit": cv.git_state(),
              "test_rows_sha256": cv.rows_digest(pairs[:, rows], labels[rows], pair_fold[rows]),
              "shared_rows": int(rows.sum()), "all_test_rows": pairs.size(1), "train_log_max": log_max,
              "message_edges_without_adp": {name: float(torch.isnan(inputs[name].pos_s).float().mean())
                                            for name in splits},
              "euclidean_check": checks, "training": training,
              "metrics": {m: ac.ranking_metrics(y, scores[m]) for m in MODELS}}
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    for m in MODELS:
        print(f"{m:<24} ROC-AUC {result['metrics'][m]['roc_auc']:.3f}  PR-AUC {result['metrics'][m]['pr_auc']:.3f}")


def report(config):
    results = cv.load_results({**config, "cv": {**config["cv"], "out_dir": config["adp"]["out_dir"]}})
    k, seen = len(results), config["cv"]["seen_test_block"]
    unseen = [f for f in range(k) if f != seen]

    def grid(model, metric):
        if metric == "lift":
            return [[cv.lift(r, model) for r in row] for row in results]
        return [[r["metrics"][model][metric] for r in row] for row in results]

    def mean_std(v):
        return f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}"

    lines = [f"Runs on commit `{results[0][0]['commit'][:7]}`, {k} folds x {len(results[0])} seeds. Rows: test "
             "candidate pairs that also have an ADP value, the same rows for every model. Lift = PR-AUC / the "
             "shared-set positive rate (random = 1).", "",
             "| Model | " + " | ".join(f"Test block {f}" for f in range(k))
             + f" | Lift, {k} folds | Lift, {k - 1} folds without block {seen} | ROC-AUC, {k} folds |",
             "|---" * (k + 4) + "|",
             "| *shared rows* | " + " | ".join(f"{row[0]['shared_rows']:,}" for row in results) + " | | | |",
             "| *positive rate* | " + " | ".join(f"{cv.positive_rate(row[0]):.2%}" for row in results) + " | | | |",
             "| *train message edges without ADP* | "
             + " | ".join(f"{row[0]['message_edges_without_adp']['train']:.1%}" for row in results) + " | | | |"]
    for name in (ADP_GNN, ADP_DECODER):  # negatives are not cleaned of known synapses; how often they were one
        for key, what in (("negatives_known_synapse_share", "known synapses"),
                          ("negatives_message_edge_share", "current message edges")):
            lines.append(f"| *{name}: train negatives that are {what}* | "
                         + " | ".join(f"{np.mean([r['training'][name][key] for r in row]):.2%}" for row in results)
                         + " | | | |")
    for m in MODELS:
        lift = np.mean(grid(m, "lift"), axis=1)
        roc = np.mean(grid(m, "roc_auc"), axis=1)
        lines.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in lift)
                     + f" | {mean_std(lift)} | {mean_std(lift[unseen])} | {np.mean(roc):.3f} ± {np.std(roc, ddof=1):.3f} |")

    lines += ["", f"Paired PR-AUC differences, same fold and seed. 'Unseen' leaves out fold {seen}.", "",
              f"| Comparison | All {k} folds: mean ± std over folds (std over seeds) | First better | "
              f"{k - 1} unseen folds | First better | Conclusion changes? | Changes on lift? |", "|---" * 7 + "|"]
    for a, b in COMPARISONS:
        c = cv.compare(np.array(grid(a, "pr_auc")) - np.array(grid(b, "pr_auc")), seen)
        on_lift = cv.compare(np.array(grid(a, "lift")) - np.array(grid(b, "lift")), seen)["changes"]
        lines.append("| {} − {} | {:+.3f} ± {:.3f} ({:.3f}) | {} of {} | {:+.3f} ± {:.3f} ({:.3f}) | {} of {} | {} | {} |"
                     .format(a, b, *c["all"], c["wins_all"], k, *c["unseen"], c["wins_unseen"], k - 1,
                             "**YES**" if c["changes"] else "no", "**YES**" if on_lift else "no"))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(config["adp"]["out_dir"], "adp_table.md"), "x") as f:  # never overwrite
        f.write(text)
    print(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prep", "run", "report"])
    ap.add_argument("--config", default="synapse_gnn/config_adp_cv.json")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    with open(args.config) as f:
        config = json.load(f)
    if args.stage == "prep":
        prep(config)
    elif args.stage == "run":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Commit {cv.git_state()}, device {device}")
        run(config, args.fold, args.seed, device)
    else:
        report(config)


if __name__ == "__main__":
    main()
