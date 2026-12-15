"""ADP model (option ii): one value per pair, train-only scaling, weights in messages and decoder."""
import json
import pickle

import numpy as np
import pytest
import torch

from synapse_gnn import adp_cv, cv
from synapse_gnn.data import adp, spatial_split as ss
from synapse_gnn.data.spatial_split import pair_keys
from synapse_gnn.evaluation.scoring import assign_folds, build_rows, score_gnn_adp
from synapse_gnn.models.gnn import SynapsePredictor
from synapse_gnn.training import train_engine as te


def make_adp_dict(volume, ids, seed=0):
    """ADP on ~60% of ordered candidate edges (so some pairs have both directions, some one,
    some none), plus pairs beyond the candidate radius, as in the real data."""
    rng = np.random.default_rng(seed)
    n = len(ids)
    src, dst = volume.edge_index[:, torch.from_numpy(rng.random(volume.edge_index.size(1)) < 0.6)].numpy()
    far = rng.integers(0, n, size=(2, 500))
    far = far[:, far[0] != far[1]]
    d = {}
    for a, b, v in zip(np.r_[src, far[0]], np.r_[dst, far[1]], rng.integers(1, 3000, size=len(src) + far.shape[1])):
        d.setdefault(ids[a], {})[ids[b]] = float(v)
    return d


class Spy(SynapsePredictor):
    """Records what reaches message passing and the decoder."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoded, self.decoded = [], []

    def encode(self, x, edge_index, edge_weight=None):
        self.encoded.append((edge_index.cpu(), None if edge_weight is None else edge_weight.cpu()))
        return super().encode(x, edge_index, edge_weight=edge_weight)

    def decode(self, z, edge_label_index, explicit_weight=None):
        self.decoded.append((edge_label_index.cpu(), None if explicit_weight is None else explicit_weight.cpu()))
        return super().decode(z, edge_label_index, explicit_weight=explicit_weight)


@pytest.fixture
def fold0(config, volume):
    """Fold 0's split with its ADP inputs."""
    ss.generate_spatial_masks_and_stitch(cv.fold_config(config, 0))
    splits = ss.load_splits(cv.fold_config(config, 0))
    ids = json.loads(open(f"{config['paths']['data_dir']}/node_mapping.json").read())
    keys, values = adp.build_table(make_adp_dict(volume, ids), ids)
    n = len(ids)
    log_max = adp.train_log_max(keys, values, splits["train"].node_mask, n)
    inputs = {name: adp.prepare_split(d, keys, values, log_max) for name, d in splits.items()}
    return splits, keys, values, log_max, inputs


def test_table_has_one_value_per_unordered_pair_summed_over_directions():
    keys, values = adp.build_table({"a": {"b": 2.0, "c": 5.0}, "b": {"a": 3.0}}, ["a", "b", "c", "d"])
    assert keys.tolist() == [0 * 4 + 1, 0 * 4 + 2] and values.tolist() == [5.0, 5.0]
    both = adp.lookup(keys, values, torch.tensor([[0, 1, 2, 0], [1, 0, 0, 3]]), 4)
    assert both[:3].tolist() == [5.0, 5.0, 5.0] and torch.isnan(both[3])
    with pytest.raises(AssertionError, match="not in node_ids"):
        adp.build_table({"a": {"zzz": 1.0}}, ["a", "b"])


def test_missing_adp_gives_message_weight_exactly_one():
    raw = torch.tensor([float("nan"), np.e - 1, np.e ** 2 - 1], dtype=torch.float64)
    w = adp.message_weights(raw, log_max=2.0)
    assert w[0].item() == 1.0  # exactly, not approximately
    assert w[1:].tolist() == pytest.approx([1.5, 2.0])


def test_scaling_uses_train_pairs_only(fold0):
    splits, keys, values, log_max, _ = fold0
    n = splits["train"].x.size(0)
    m = splits["train"].node_mask
    inside = m[keys // n] & m[keys % n]
    assert log_max == pytest.approx(float(torch.log1p(values[inside]).max()))
    huge = values.clone()
    huge[~inside] = 1e12  # val, test and cross-split pairs must not move the scale
    assert adp.train_log_max(keys, huge, m, n) == log_max
    top = keys[inside][torch.argmax(values[inside])]
    assert adp.scaled(adp.lookup(keys, values, torch.stack([top // n, top % n]).view(2, 1), n), log_max).item() \
        == pytest.approx(1.0)


def check_messages(model, data, msg_weight_of):
    """Every recorded message edge stays inside the split, appears once per pair, and carries its ADP weight."""
    n = data.x.size(0)
    assert model.encoded, "encode was never called"
    for edges, weight in model.encoded:
        assert data.node_mask[edges].all(), "a message edge crosses splits"
        k = pair_keys(edges, n)
        assert k.unique().numel() == k.numel(), "a pair appears more than once among the message edges"
        assert torch.equal(weight, msg_weight_of(edges).float())


def test_adp_reaches_message_weights_and_decoder_in_training(fold0):
    splits, keys, values, log_max, inputs = fold0
    train = splits["train"]
    n = train.x.size(0)
    torch.manual_seed(0)
    model = Spy(8, 8, use_edge_weights=True)
    opt = torch.optim.Adam(model.parameters())
    te.adp_region_step(model, train.x[:, :8], train.edge_label_index, inputs["train"], opt, 200, use_messages=True)
    check_messages(model, train, lambda e: adp.message_weights(adp.lookup(keys, values, e, n), log_max))
    assert model.encoded[0][0].size(1) > 0
    assert (model.encoded[0][1] == 1.0).any() and (model.encoded[0][1] > 1.0).any(), \
        "the test data should have message edges with and without ADP"
    targets, s = model.decoded[0]
    assert s is not None and torch.equal(s, adp.scaled(adp.lookup(keys, values, targets, n), log_max))
    assert not torch.isnan(s).any()

    model = Spy(8, 8, use_edge_weights=True)
    te.adp_region_step(model, train.x[:, :8], train.edge_label_index, inputs["train"], opt, 200, use_messages=False)
    assert model.encoded[0][0].size(1) == 0 and model.decoded[0][1] is not None


def test_adp_reaches_message_weights_and_decoder_in_scoring(fold0):
    splits, keys, values, log_max, inputs = fold0
    test = splits["test"]
    n = test.x.size(0)
    pairs, labels = build_rows(test)
    fold = assign_folds(labels, te.EVAL_SEED)
    rows, row_s = te.adp_rows(inputs["test"], test, pairs)
    assert 0 < int(rows.sum()) < rows.numel()
    model = Spy(8, 8, use_edge_weights=True)
    scores = score_gnn_adp(model, test, pairs, fold, rows, list(range(8)), "cpu", True, inputs["test"].msg_weight, row_s)
    assert scores.shape == (int(rows.sum()),)
    check_messages(model, test, lambda e: adp.message_weights(adp.lookup(keys, values, e, n), log_max))
    scored = torch.cat([p for p, _ in model.decoded], dim=1)
    s = torch.cat([w for _, w in model.decoded])
    assert torch.equal(s, adp.scaled(adp.lookup(keys, values, scored, n), log_max))
    # every shared row is scored once per direction, and no other row is scored
    assert pair_keys(scored, n).unique().numel() == int(rows.sum()) and scored.size(1) == 2 * int(rows.sum())


def test_weights_change_the_model_output():
    """use_edge_weights=True must not ignore them: both inputs move the logits."""
    torch.manual_seed(0)
    model = SynapsePredictor(4, 8, use_edge_weights=True)
    x, edges, pairs = torch.randn(5, 4), torch.tensor([[0, 1, 2], [1, 2, 3]]), torch.tensor([[1], [2]])
    base = model.decode(model.encode(x, edges, torch.ones(3)), pairs, torch.tensor([0.5]))
    assert not torch.allclose(base, model.decode(model.encode(x, edges, torch.full((3,), 2.0)), pairs, torch.tensor([0.5])))
    assert not torch.allclose(base, model.decode(model.encode(x, edges, torch.ones(3)), pairs, torch.tensor([0.9])))


def test_a_target_without_adp_is_refused(fold0):
    splits, _, _, _, inputs = fold0
    bad = inputs["train"]
    bad = adp.AdpSplit(bad.msg_weight, bad.pos_s, bad.cands, torch.full_like(bad.cand_s, float("nan")))
    with pytest.raises(AssertionError, match="no ADP value"):
        te.adp_region_step(SynapsePredictor(8, 8), splits["train"].x[:, :8], splits["train"].edge_label_index,
                           bad, torch.optim.Adam(SynapsePredictor(8, 8).parameters()), 50, True)


def test_adp_cv_end_to_end(config, volume, tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "git_state", lambda: "abc1234")
    config = {**config, "cv": {**config["cv"], "seeds": [0]}}
    ids = json.loads(open(f"{config['paths']['data_dir']}/node_mapping.json").read())
    source = tmp_path / "adp_data.pkl"
    with open(source, "wb") as f:
        pickle.dump(make_adp_dict(volume, ids), f)
    config["adp"] = {"source": str(source), "node_ids": f"{config['paths']['data_dir']}/node_mapping.json",
                     "table": str(tmp_path / "adp" / "adp_pairs.pt"), "out_dir": str(tmp_path / "adp_cv")}
    adp_cv.prep(config)
    with pytest.raises(FileExistsError):
        adp_cv.prep(config)
    for fold in range(5):
        ss.generate_spatial_masks_and_stitch(cv.fold_config(config, fold))
        cv.run(config, fold, 0, "cpu")  # the Euclidean checkpoints the ADP run re-scores
        adp_cv.run(config, fold, 0, "cpu")

    results = cv.load_results({**config, "cv": {**config["cv"], "out_dir": config["adp"]["out_dir"]}})
    for row in results:
        r = row[0]
        assert set(r["metrics"]) == set(adp_cv.MODELS)
        assert len({(m["rows"], m["positives"]) for m in r["metrics"].values()}) == 1  # same rows for all
        assert r["metrics"]["random"]["rows"] == r["shared_rows"] < r["all_test_rows"]
        assert cv.lift(r, "random") == pytest.approx(1.0)
        for name, c in r["euclidean_check"].items():
            assert abs(c["rescored_pr_auc"] - c["recorded_pr_auc"]) < adp_cv.RESCORE_TOLERANCE, name
        assert set(r["training"]) == {adp_cv.ADP_GNN, adp_cv.ADP_DECODER}
        for t in r["training"].values():
            assert 0 <= t["negatives_message_edge_share"] <= t["negatives_known_synapse_share"] < 1
        assert 0 < r["message_edges_without_adp"]["train"] < 1

    text = adp_cv.report(config)
    assert all(m in text for m in adp_cv.MODELS) and "Lift, 4 folds without block 2" in text
    assert all(f"| {a} − {b} |" in text for a, b in adp_cv.COMPARISONS)
    with pytest.raises(FileExistsError):
        adp_cv.report(config)
    with pytest.raises(FileExistsError):
        adp_cv.run(config, 0, 0, "cpu")


@pytest.mark.parametrize("model, shift", [("GNN (dense training)", 0.0021),
                                          ("trained without message edges", 0.0021),
                                          ("logistic baseline", 2e-6)])
def test_rescoring_stops_when_a_recorded_pr_auc_is_changed(config, volume, tmp_path, model, shift):
    """adp_cv.run re-scores the Euclidean checkpoints and the baseline; a recorded value just
    outside its tolerance (2e-3 for the GNNs, 1e-6 for the baseline) must stop the run."""
    config = {**config, "cv": {**config["cv"], "seeds": [0]}}
    ids = json.loads(open(f"{config['paths']['data_dir']}/node_mapping.json").read())
    source = tmp_path / "adp_data.pkl"
    with open(source, "wb") as f:
        pickle.dump(make_adp_dict(volume, ids), f)
    config["adp"] = {"source": str(source), "node_ids": f"{config['paths']['data_dir']}/node_mapping.json",
                     "table": str(tmp_path / "adp" / "adp_pairs.pt"), "out_dir": str(tmp_path / "adp_cv")}
    adp_cv.prep(config)
    ss.generate_spatial_masks_and_stitch(cv.fold_config(config, 0))
    cv.run(config, 0, 0, "cpu")
    path = f"{config['cv']['out_dir']}/fold0/seed0/result.json"
    with open(path) as f:
        recorded = json.load(f)
    recorded["metrics"][model]["pr_auc"] += shift
    with open(path, "w") as f:
        json.dump(recorded, f)
    with pytest.raises(AssertionError, match="does not match its recorded"):
        adp_cv.run(config, 0, 0, "cpu")


def test_adp_training_negatives_come_only_from_shared_pairs(fold0):
    """Shared pair = a train candidate edge that has an ADP value. Checked against the raw table,
    first for the pool negatives are drawn from, then for every negative actually drawn."""
    splits, keys, values, _, inputs = fold0
    train, a = splits["train"], inputs["train"]
    n = train.x.size(0)
    is_candidate = lambda e: torch.isin(pair_keys(e, n), pair_keys(train.edge_index, n))
    has_adp = lambda e: ~torch.isnan(adp.lookup(keys, values, e, n))
    assert is_candidate(a.cands).all() and has_adp(a.cands).all(), "the negative pool has a non-shared pair"

    torch.manual_seed(0)
    model = Spy(8, 8, use_edge_weights=True)
    x, pos = train.x[:, :8], train.edge_label_index
    for _ in range(20):
        te.adp_region_step(model, x, pos, a, torch.optim.Adam(model.parameters()), 50, True)
        drawn, _ = model.decoded[-1]
        negatives = drawn[:, drawn.size(1) // 2:]  # decode gets [targets, negatives], k of each
        assert is_candidate(negatives).all() and has_adp(negatives).all(), "a negative is not a shared pair"


@pytest.mark.parametrize("use_adp", [False, True])
def test_negative_noise_is_counted_without_changing_training(fold0, use_adp):
    """Logging the share of negatives that are known synapses or message edges must not change a
    single draw: same seed, same loss and weights with and without it. The counts match a recount."""
    splits, _, _, _, inputs = fold0
    train = splits["train"]
    x, pos, n = train.x[:, :8], train.edge_label_index, train.x.size(0)

    def steps(noise):
        torch.manual_seed(0)
        model = Spy(8, 8, use_edge_weights=use_adp)
        opt = torch.optim.Adam(model.parameters())
        losses = []
        for _ in range(5):
            if use_adp:
                losses.append(te.adp_region_step(model, x, pos, inputs["train"], opt, 50, True, noise=noise))
            else:
                losses.append(te.full_region_step(model, x, pos, train.edge_index, opt, 50, True, noise=noise))
        return model, losses

    noise = []
    logged, losses = steps(noise)
    plain, plain_losses = steps(None)
    assert losses == plain_losses
    assert all(torch.equal(p, q) for p, q in zip(logged.parameters(), plain.parameters()))
    assert len(noise) == 5 and sum(c[0] for c in noise) > 0  # the toy volume does draw some synapses
    for (known, message, drawn), (messages, _), (decoded, _) in zip(noise, logged.encoded, logged.decoded):
        negatives = decoded[:, decoded.size(1) // 2:]
        keys = pair_keys(negatives, n)
        assert drawn == negatives.size(1)
        assert known == int(torch.isin(keys, pair_keys(pos, n)).sum())
        assert message == int(torch.isin(keys, pair_keys(messages, n)).sum()) <= known


def test_negative_noise_script_matches_its_expectation(config, volume, tmp_path, monkeypatch):
    """scripts/negative_noise.py: replayed shares agree with the exact expectation, the no-message
    variant has no message-edge negatives, and the output is never overwritten."""
    import runpy
    import sys
    config = {**config, "cv": {**config["cv"], "seeds": [0]}}
    ss.generate_spatial_masks_and_stitch(cv.fold_config(config, 0))
    cv.run(config, 0, 0, "cpu")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    argv = ["negative_noise.py", "--config", str(path), "--fold", "0", "--out", str(tmp_path / "noise")]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path("scripts/negative_noise.py", run_name="__main__")
    runs = json.loads((tmp_path / "noise" / "fold0.json").read_text())["runs"]
    for name, r in runs.items():
        assert r["replayed_known_synapse_share"] == pytest.approx(r["expected_known_synapse_share"], abs=0.02)
        assert r["replayed_message_edge_share"] == pytest.approx(r["expected_message_edge_share"], abs=0.02)
    assert runs["seed0/no_messages"]["replayed_message_edge_share"] == 0
    assert runs["seed0/dense"]["expected_known_synapse_share"] > 0
    with pytest.raises(AssertionError, match="never overwritten"):
        runpy.run_path("scripts/negative_noise.py", run_name="__main__")
