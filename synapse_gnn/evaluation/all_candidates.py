"""Scores every candidate pair in a region at its real synapse rate, plus a baseline.

Each unordered candidate pair is one row, scored exactly once:
  * Two folds. Positives and negatives are both split in half at random. While fold f
    is scored, only the positives of the other fold are message edges, so no pair is
    ever scored while it is a message edge, and the synapse rate is unchanged.
  * Both directions. The stored direction of a synapse (pre -> post) is part of the
    label, so a pair's score is max(score(a, b), score(b, a)) for every model.
"""
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from synapse_gnn.data.spatial_split import pair_keys
from synapse_gnn.evaluation.metrics import run_inductive_evaluation

LEGACY_LABEL = "legacy protocol (direction-asymmetric)"
NUM_FOLDS = 2


# ---------------------------------------------------------------- rows and folds
def build_rows(data):
    """(pairs [2, R], labels [R]): every unordered candidate pair, once, with its label."""
    n = data.x.size(0)
    keys = torch.unique(pair_keys(data.edge_index, n))
    pos_keys = pair_keys(data.edge_label_index, n)
    assert torch.isin(pos_keys, keys).all(), "a synapse is outside the candidate graph"
    labels = torch.isin(keys, pos_keys)
    assert int(labels.sum()) == pos_keys.numel(), "duplicate synapse pairs"
    return torch.stack([keys // n, keys % n]), labels


def assign_folds(labels, seed):
    """Random halves of the positives and, separately, of the negatives."""
    g = torch.Generator().manual_seed(seed)
    fold = torch.empty(labels.numel(), dtype=torch.long)
    for group in (labels, ~labels):
        idx = torch.nonzero(group).view(-1)
        fold[idx[torch.randperm(idx.numel(), generator=g)]] = torch.arange(idx.numel()) % NUM_FOLDS
    return fold


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def score_pairs(model, x, message_edges, pairs, device, chunk=1_000_000):
    """max over both directions of the model's probability for each pair."""
    z = model.encode(x, message_edges.to(device))
    out = []
    for start in range(0, pairs.size(1), chunk):
        p = pairs[:, start:start + chunk].to(device)
        out.append(torch.sigmoid(torch.maximum(model.decode(z, p), model.decode(z, p.flip(0)))).cpu())
    return torch.cat(out)


def score_gnn(model, data, pairs, fold, cols, device, use_messages=True):
    """Two-fold scores for every row. use_messages=False hides all known synapses from the GNN."""
    model.eval()
    n = data.x.size(0)
    x = data.x[:, cols].to(device)
    row_keys = pair_keys(pairs, n)  # sorted, because build_rows uses torch.unique
    pos = data.edge_label_index
    pos_fold = fold[torch.searchsorted(row_keys, pair_keys(pos, n))]

    scores = torch.full((pairs.size(1),), float("nan"))
    times_scored = torch.zeros(pairs.size(1), dtype=torch.long)
    for f in range(NUM_FOLDS):
        rows = fold == f
        messages = pos[:, pos_fold != f] if use_messages else pos[:, :0]
        assert not torch.isin(pair_keys(messages, n), row_keys[rows]).any(), "scored pair is a message edge"
        scores[rows] = score_pairs(model, x, messages, pairs[:, rows], device)
        times_scored[rows] += 1
    assert (times_scored == 1).all() and torch.isfinite(scores).all(), "a pair was not scored exactly once"
    return scores.numpy()


# ---------------------------------------------------------------- baseline
def baseline_features(x, cols, src, dst):
    f = x[:, cols].double().numpy()
    f = np.sign(f) * np.log1p(np.abs(f))  # compresses the heavy tails a linear model can't handle
    return np.hstack([f[src], f[dst]])


def fit_baseline(train_data, cols, max_pairs, seed):
    """Logistic regression on the GNN's node features for both endpoints. Train split only."""
    rng = np.random.default_rng(seed)
    n = train_data.x.size(0)
    pos = train_data.edge_label_index
    neg = train_data.edge_index[:, ~torch.isin(pair_keys(train_data.edge_index, n), pair_keys(pos, n))]
    k = min(pos.size(1), neg.size(1), max_pairs)
    pos = pos[:, rng.choice(pos.size(1), k, replace=False)].numpy()
    neg = neg[:, rng.choice(neg.size(1), k, replace=False)].numpy()
    features = np.vstack([baseline_features(train_data.x, cols, *pos),
                          baseline_features(train_data.x, cols, *neg)])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return clf.fit(features, np.r_[np.ones(k), np.zeros(k)])


def score_baseline(clf, data, pairs, cols):
    src, dst = pairs.numpy()
    return np.maximum(clf.predict_proba(baseline_features(data.x, cols, src, dst))[:, 1],
                      clf.predict_proba(baseline_features(data.x, cols, dst, src))[:, 1])


# ---------------------------------------------------------------- metrics
def best_f1_point(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return {"threshold": float(t[i]), "precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i])}


def at_threshold(y, s, threshold):
    pred = s >= threshold
    tp = int((pred & (y == 1)).sum())
    precision, recall = tp / max(int(pred.sum()), 1), tp / int((y == 1).sum())
    return {"threshold": threshold, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12)}


def ranking_metrics(y, s):
    """A random model's PR-AUC equals the share of positives, so report it next to PR-AUC."""
    return {"rows": len(y), "positives": int(y.sum()), "roc_auc": float(roc_auc_score(y, s)),
            "pr_auc": float(average_precision_score(y, s)), "random_pr_auc": float(y.mean())}


def balanced_rows(y, seed):
    """All positives plus an equal number of random negatives."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = min(len(pos), len(neg))
    return np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])


# ---------------------------------------------------------------- entry point
def run_full_evaluation(model, model_path, splits, config, device):
    """Scores test once with every model and writes comparison.json and test_rows.npz."""
    seed = config["seed"]
    cols = config["architecture"]["selected_features"]
    out_dir = config["paths"]["visualization_output"]

    # The original balanced protocol, code unchanged, for comparison with the paper.
    legacy = run_inductive_evaluation(model, model_path, splits["train"], splits["test"], config, device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    clf = fit_baseline(splits["train"], cols, config["baseline"]["max_train_pairs"], seed)

    labels, scores, rows = {}, {}, {}
    for name in ("val", "test"):
        data = splits[name]
        pairs, y = build_rows(data)
        fold = assign_folds(y, seed)
        rows[name] = {"pairs": pairs.numpy(), "fold": fold.numpy()}
        labels[name] = y.numpy().astype(int)
        scores[name] = {
            "GNN": score_gnn(model, data, pairs, fold, cols, device),
            "GNN, no message edges": score_gnn(model, data, pairs, fold, cols, device, use_messages=False),
            "logistic baseline": score_baseline(clf, data, pairs, cols),
            "random": np.zeros(pairs.size(1)),  # a constant score ranks nothing, like a random model
        }

    y = labels["test"]
    bal = balanced_rows(y, seed)
    results = {LEGACY_LABEL: legacy}
    for name, s in scores["test"].items():
        threshold = best_f1_point(labels["val"], scores["val"][name])["threshold"]
        results[name] = {"balanced": ranking_metrics(y[bal], s[bal]), "real_rate": ranking_metrics(y, s),
                         "best_f1_on_test": best_f1_point(y, s),
                         "at_threshold_chosen_on_val": at_threshold(y, s, threshold)}

    np.savez_compressed(os.path.join(out_dir, "test_rows.npz"), label=y, **rows["test"],
                        **{k.replace(", ", "_").replace(" ", "_"): v
                           for k, v in scores["test"].items()})
    with open(os.path.join(out_dir, "comparison.json"), "w") as f:
        json.dump(results, f, indent=2)
    print_table(results)
    return results


def print_table(results):
    """val P / val R use the threshold chosen on val. F1 P / F1 R use the best threshold on test,
    which is optimistic. The legacy protocol has no val threshold."""
    print(f"\n{'model':<40}{'real ROC':>9}{'real PR':>9}{'bal ROC':>9}{'bal PR':>9}"
          f"{'val P':>8}{'val R':>8}{'F1 P':>8}{'F1 R':>8}")
    for name, r in results.items():
        if name == LEGACY_LABEL:
            if r:
                print(f"{name:<40}{'-':>9}{'-':>9}{r['roc_auc']:>9.3f}{r['pr_auc']:>9.3f}")
            continue
        real, bal, val, best = (r[k] for k in ("real_rate", "balanced", "at_threshold_chosen_on_val", "best_f1_on_test"))
        print(f"{name:<40}{real['roc_auc']:>9.3f}{real['pr_auc']:>9.3f}{bal['roc_auc']:>9.3f}{bal['pr_auc']:>9.3f}"
              f"{val['precision']:>8.3f}{val['recall']:>8.3f}{best['precision']:>8.3f}{best['recall']:>8.3f}")
