"""The guarantees of the real-rate evaluation."""
import numpy as np
import pytest
import torch

from synapse_gnn.data.spatial_split import build_splits
from synapse_gnn.evaluation import all_candidates as ac


class SpyModel(torch.nn.Module):
    """Records what it is shown. Its score depends on direction: s(a, b) != s(b, a)."""
    def __init__(self):
        super().__init__()
        self.messages, self.scored = [], []

    def encode(self, x, edge_index, edge_weight=None):
        self.messages.append(edge_index.clone())
        self.scored.append([])
        return x

    def decode(self, z, e, explicit_weight=None):
        self.scored[-1].append(e.clone())
        return z[e[0], 0] - 2 * z[e[1], 1]


def pair_set(edge_index):
    return {frozenset(p) for p in edge_index.T.tolist()}


@pytest.fixture
def test_split(volume, sp):
    return build_splits(volume, sp)[0]["test"]


@pytest.fixture
def rows(test_split):
    pairs, labels = ac.build_rows(test_split)
    return pairs, labels, ac.assign_folds(labels, seed=0)


def test_rows_are_every_candidate_pair_once_at_the_real_rate(test_split, rows):
    pairs, labels, _ = rows
    assert pairs.size(1) == len(pair_set(pairs))
    assert pair_set(pairs) == pair_set(test_split.edge_index)
    assert pair_set(pairs[:, labels]) == pair_set(test_split.edge_label_index)


def test_both_classes_are_split_in_half(rows):
    _, labels, fold = rows
    for group in (labels, ~labels):
        counts = torch.bincount(fold[group], minlength=2)
        assert abs(counts[0] - counts[1]) <= 1


def test_every_pair_scored_once_and_never_while_a_message_edge(test_split, rows):
    pairs, _, fold = rows
    spy = SpyModel()
    ac.score_gnn(spy, test_split, pairs, fold, list(range(8)), "cpu")
    assert len(spy.messages) == 2
    scored = []
    for messages, chunks in zip(spy.messages, spy.scored):
        forward, backward = chunks
        assert torch.equal(forward, backward.flip(0))  # both directions
        assert messages.size(1) > 0 and not pair_set(messages) & pair_set(forward)
        scored.append(pair_set(forward))
    assert not scored[0] & scored[1]
    assert scored[0] | scored[1] == pair_set(pairs)
    assert pair_set(torch.cat(spy.messages, dim=1)) == pair_set(test_split.edge_label_index)


def test_no_message_row_hides_every_synapse(test_split, rows):
    pairs, _, fold = rows
    spy = SpyModel()
    ac.score_gnn(spy, test_split, pairs, fold, list(range(8)), "cpu", use_messages=False)
    assert all(m.size(1) == 0 for m in spy.messages)


def test_scores_are_max_of_both_directions(test_split, rows, volume, sp):
    pairs, _, fold = rows
    cols = list(range(8))
    gnn = ac.score_gnn(SpyModel(), test_split, pairs, fold, cols, "cpu")
    z = test_split.x
    both = torch.stack([z[a, 0] - 2 * z[b, 1] for a, b in (pairs, pairs.flip(0))])
    assert np.allclose(gnn, torch.sigmoid(both.max(0).values).numpy())
    assert np.array_equal(gnn, ac.score_gnn(SpyModel(), test_split, pairs.flip(0), fold, cols, "cpu"))

    features = ac.node_features(cols)
    clf = ac.fit_baseline(build_splits(volume, sp)[0]["train"], features, 500, seed=0)
    assert np.array_equal(ac.score_baseline(clf, test_split, pairs, features),
                          ac.score_baseline(clf, test_split, pairs.flip(0), features))


def test_metrics_on_a_known_example():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    m = ac.ranking_metrics(y, s)
    assert m["roc_auc"] == pytest.approx(5 / 6)  # 5 of 6 (positive, negative) pairs in order
    assert m["pr_auc"] == pytest.approx((1 + 2 / 3) / 2)
    assert m["random_pr_auc"] == pytest.approx(0.4)
    best = ac.best_f1_point(y, s)
    assert (best["threshold"], best["recall"]) == (0.7, 1.0) and best["f1"] == pytest.approx(0.8)
    assert ac.at_threshold(y, s, 0.7) == pytest.approx(best)


def test_reported_threshold_comes_from_val(volume, sp, tmp_path, monkeypatch):
    """The saved threshold is the best-F1 point on val, applied unchanged to test."""
    splits = build_splits(volume, sp)[0]
    monkeypatch.setattr(ac, "run_inductive_evaluation", lambda *_: None)
    model = SpyModel()
    torch.save(model.state_dict(), tmp_path / "m.pth")
    config = {"seed": 0, "architecture": {"selected_features": list(range(8))},
              "paths": {"visualization_output": str(tmp_path)}, "baseline": {"max_train_pairs": 500}}
    result = ac.run_full_evaluation(model, tmp_path / "m.pth", splits, config, "cpu")["GNN"]
    scored = {}
    for name in ("val", "test"):
        pairs, y = ac.build_rows(splits[name])
        fold = ac.assign_folds(y, 0)
        scored[name] = y.numpy().astype(int), ac.score_gnn(model, splits[name], pairs, fold, list(range(8)), "cpu")
    threshold = ac.best_f1_point(*scored["val"])["threshold"]
    assert result["at_threshold_chosen_on_val"] == ac.at_threshold(*scored["test"], threshold)


def test_random_row_gives_the_theoretical_values():
    y = np.array([1] * 2 + [0] * 98)
    m = ac.ranking_metrics(y, np.zeros(100))
    assert m["roc_auc"] == 0.5 and m["pr_auc"] == pytest.approx(0.02)


def test_single_feature_baselines_use_only_their_feature(volume, sp):
    splits = build_splits(volume, sp)[0]
    test = splits["test"]
    pairs, _ = ac.build_rows(test)
    for features, used in ((ac.soma_distance, [8, 9, 10]), (ac.node_features([1]), [1])):
        clf = ac.fit_baseline(splits["train"], features, 500, seed=0)
        before = ac.score_baseline(clf, test, pairs, features)
        scrambled = test.clone()
        scrambled.x = torch.randn_like(test.x)
        scrambled.x[:, used] = test.x[:, used]
        assert np.array_equal(before, ac.score_baseline(clf, scrambled, pairs, features))
    a, b = pairs[:, 0]
    expected = (test.x[a, 8:11].double() - test.x[b, 8:11].double()).norm() / 1000
    assert ac.soma_distance(test.x, *pairs[:, :1].numpy())[0, 0] == pytest.approx(float(expected))
