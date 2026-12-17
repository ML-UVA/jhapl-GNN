"""Training variants, checkpoint selection and logging."""
import csv
import json

import pytest
import torch
from sklearn.metrics import average_precision_score

from synapse_gnn.data.spatial_split import build_splits, pair_keys
from synapse_gnn.evaluation import scoring
from synapse_gnn.models.gnn import SynapsePredictor
from synapse_gnn.training import train_engine as te

COLS = list(range(8))


class Recorder(SynapsePredictor):
    """The real model, recording the message edges and targets of every call."""
    def __init__(self):
        super().__init__(8, 8, use_edge_weights=False)
        self.messages, self.targets = [], []

    def encode(self, x, edge_index, edge_weight=None):
        self.messages.append(edge_index.clone())
        return super().encode(x, edge_index, edge_weight)

    def decode(self, z, e, explicit_weight=None):
        self.targets.append(e.clone())
        return super().decode(z, e, explicit_weight)


@pytest.fixture
def splits(volume, sp):
    return build_splits(volume, sp)[0]


def one_step(train, use_messages, num_targets=50):
    torch.manual_seed(0)
    model = Recorder()
    te.full_region_step(model, train.x[:, COLS], train.edge_label_index, train.edge_index,
                        torch.optim.Adam(model.parameters()), num_targets, use_messages)
    return model.messages[0], model.targets[0]


def test_dense_step_hides_its_targets_and_stays_in_train(splits):
    train = splits["train"]
    n = train.x.size(0)
    messages, targets = one_step(train, use_messages=True)
    positives, negatives = targets[:, :50], targets[:, 50:]
    assert negatives.size(1) == 50
    assert torch.isin(pair_keys(positives, n), pair_keys(train.edge_label_index, n)).all()
    assert not torch.isin(pair_keys(positives, n), pair_keys(messages, n)).any()
    assert train.node_mask[messages].all() and train.node_mask[targets].all()


def test_dense_step_has_the_same_message_density_as_evaluation(splits):
    """Share of a region's synapses used as message edges: one half, in training and in scoring."""
    messages, _ = one_step(splits["train"], use_messages=True)
    in_training = messages.size(1) / splits["train"].edge_label_index.size(1)
    recorder = Recorder()
    pairs, labels = scoring.build_rows(splits["test"])
    scoring.score_gnn(recorder, splits["test"], pairs, scoring.assign_folds(labels, 0), COLS, "cpu")
    for m in recorder.messages:
        assert m.size(1) / splits["test"].edge_label_index.size(1) == pytest.approx(in_training, abs=0.02)


def test_no_messages_differs_from_dense_only_in_the_messages(splits):
    dense_messages, dense_targets = one_step(splits["train"], use_messages=True)
    no_messages, same_targets = one_step(splits["train"], use_messages=False)
    assert dense_messages.size(1) > 0 and no_messages.size(1) == 0
    assert torch.equal(dense_targets, same_targets)


@pytest.mark.parametrize("variant", te.VARIANTS)
def test_messages_are_hidden_in_training_and_validation_only_for_no_messages(splits, config, tmp_path, variant):
    config["training"]["variant"] = variant
    (tmp_path / "models").mkdir()
    model = Recorder()
    te.run_training(model, splits["train"], splits["val"], config, "cpu")
    assert all((m.size(1) == 0) == (variant == "no_messages") for m in model.messages)


def test_checkpoint_is_the_epoch_with_best_real_rate_val_pr_auc(splits, config, tmp_path):
    config["training"].update(epochs=5, variant="dense")
    (tmp_path / "models").mkdir()
    model = SynapsePredictor(8, 8, False)
    path = te.run_training(model, splits["train"], splits["val"], config, "cpu")
    summary = json.loads((tmp_path / "models" / "training_summary.json").read_text())
    with open(tmp_path / "models" / "training_log.csv") as f:
        log = [float(r["val_pr_auc"]) for r in csv.DictReader(f)]
    assert summary["val_pr_auc"] == pytest.approx(max(log))
    assert summary["chosen_epoch"] == log.index(max(log)) + 1

    model.load_state_dict(torch.load(path, weights_only=True))
    pairs, labels = scoring.build_rows(splits["val"])
    assert pairs.size(1) == splits["val"].edge_index.size(1) // 2  # every candidate pair: the real rate
    scores = scoring.score_gnn(model, splits["val"], pairs, scoring.assign_folds(labels, te.EVAL_SEED), COLS, "cpu")
    assert average_precision_score(labels.numpy(), scores) == pytest.approx(summary["val_pr_auc"])


@pytest.mark.parametrize("pr_aucs,epochs_run,chosen,reason", [
    ([0.1, 0.4, 0.2], 3, 2, "reached the limit of 3 epochs"),
    ([0.1, 0.4] + [0.3] * 20, 12, 2, "early stopping"),
])
def test_log_and_stop_reason(splits, config, tmp_path, monkeypatch, pr_aucs, epochs_run, chosen, reason):
    scripted = iter(pr_aucs)
    monkeypatch.setattr(te, "average_precision_score", lambda *_: next(scripted))
    config["training"]["epochs"] = len(pr_aucs)
    (tmp_path / "models").mkdir()
    te.run_training(SynapsePredictor(8, 8, False), splits["train"], splits["val"], config, "cpu")
    with open(tmp_path / "models" / "training_log.csv") as f:
        log = list(csv.DictReader(f))
    assert [float(r["val_pr_auc"]) for r in log] == pr_aucs[:epochs_run]
    assert all(float(r["train_loss"]) > 0 and float(r["seconds"]) >= 0 for r in log)
    summary = json.loads((tmp_path / "models" / "training_summary.json").read_text())
    assert (summary["chosen_epoch"], summary["epochs_run"]) == (chosen, epochs_run)
    assert summary["stop_reason"].startswith(reason)
