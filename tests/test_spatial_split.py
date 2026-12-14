"""The guarantees of the spatial split, measured with plain Python sets and brute-force
distances instead of the helpers the split itself uses."""
import copy
import csv
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from synapse_gnn.data import spatial_split as ss


def pair_set(edge_index):
    return {frozenset(p) for p in edge_index.T.tolist()}


@pytest.fixture
def splits(volume, sp):
    return ss.build_splits(volume, sp)[0]


# ------------------------------------------------------------ disjoint and far apart
@pytest.mark.parametrize("val_block,test_block", [(3, 2), (0, 4), (4, 0), (1, 3)])
def test_neurons_disjoint_and_at_least_buffer_apart(volume, sp, val_block, test_block):
    sp.update(val_block=val_block, test_block=test_block)
    splits, _ = ss.build_splits(volume, sp)
    for a, b in combinations(ss.SPLITS, 2):
        na, nb = (set(torch.nonzero(splits[s].node_mask).view(-1).tolist()) for s in (a, b))
        assert na and nb and not na & nb
        for cols in ([11, 12, 13], [8, 9, 10]):  # centroid, soma
            ca, cb = (volume.x[splits[s].node_mask][:, cols].double() for s in (a, b))
            assert torch.cdist(ca, cb).min() >= sp["buffer_nm"]


def test_neuron_stays_only_if_centroid_and_soma_agree(sp):
    """Boundaries between roles sit near 400, 600 and 800 um. Last five neurons are the cases."""
    um = torch.arange(0, 1000, 2.0)
    cases = [(500, 500), (500, 700), (500, 590), (590, 500), (100, 900)]  # (centroid, soma)
    centroid = torch.cat([um, torch.tensor([c for c, _ in cases], dtype=torch.float)])
    soma = torch.cat([um, torch.tensor([s for _, s in cases], dtype=torch.float)])
    x = torch.zeros(len(centroid), 14)
    x[:, 11], x[:, 8] = centroid * 1000, soma * 1000
    role, axis = ss.assign_roles(x, sp)
    assert axis == 0
    # both in test | soma in val | soma in buffer | centroid in buffer | both in train (either side)
    assert role[-5:].tolist() == [2, -1, -1, -1, 0]
    centroid_only, _ = ss.assign_roles(x, {**sp, "buffer_coords": ["centroid"]})
    assert centroid_only[-5:].tolist() == [2, 2, 2, -1, 0]  # what the old rule let through


def test_two_copies_of_one_cell_never_land_in_different_splits(volume, sp):
    """Same soma, centroid pulled 200 um along the axis by a long axon (the real failure)."""
    copy_ = volume.clone()
    copy_.x = torch.cat([volume.x, volume.x])
    copy_.x[volume.x.size(0):, 11] += 200_000
    role, _ = ss.assign_roles(copy_.x, sp)
    first, second = role[:volume.x.size(0)], role[volume.x.size(0):]
    kept = (first >= 0) & (second >= 0)
    assert kept.any() and (first[kept] == second[kept]).all()
    first, second = ss.assign_roles(copy_.x, {**sp, "buffer_coords": ["centroid"]})[0].reshape(2, -1)
    kept = (first >= 0) & (second >= 0)
    assert (first[kept] != second[kept]).any()  # the centroid-only rule does split them


def test_verifier_rejects_close_somas(volume, sp, tmp_path):
    """scripts/verify_split.py passes the new split and fails a centroid-only one."""
    script = Path(__file__).resolve().parent.parent / "scripts" / "verify_split.py"
    for coords, expected in ((["centroid", "soma"], 0), (["centroid"], 1)):
        folder = tmp_path / "_".join(coords)
        folder.mkdir()
        for name, d in ss.build_splits(volume, {**sp, "buffer_coords": coords})[0].items():
            torch.save(d, folder / f"{name}_data.pt")
        run = subprocess.run([sys.executable, script, folder, str(sp["buffer_nm"])], capture_output=True, text=True)
        assert run.returncode == expected, run.stdout + run.stderr
        assert run.stdout.strip().endswith("FAIL" if expected else "PASS")


def test_edges_only_touch_neurons_of_their_split(splits):
    for d in splits.values():
        assert d.node_mask[d.edge_index].all() and d.node_mask[d.edge_label_index].all()


def test_no_pair_in_two_splits(splits):
    for a, b in combinations(ss.SPLITS, 2):
        assert not pair_set(splits[a].edge_label_index) & pair_set(splits[b].edge_label_index)
        assert not pair_set(splits[a].edge_index) & pair_set(splits[b].edge_index)


# ------------------------------------------------------------ labels
def test_dedup_keeps_one_copy_per_unordered_pair():
    e = torch.tensor([[0, 1, 0, 2, 3, 3], [1, 0, 1, 3, 2, 3]])
    assert ss.unique_pairs(e, 4).tolist() == [[0, 2], [1, 3]]  # first direction kept, self-loop gone


def test_split_labels_are_unique_and_complete(volume, splits):
    all_pos = {p for p in pair_set(volume.edge_label_index) if len(p) == 2}
    cand = pair_set(volume.edge_index)
    for d in splits.values():
        kept = pair_set(d.edge_label_index)
        assert len(kept) == d.edge_label_index.size(1) > 0
        region = set(torch.nonzero(d.node_mask).view(-1).tolist())
        assert kept == {p for p in all_pos & cand if p <= region}  # nothing lost, nothing invented


def test_positives_within_candidates_switch(volume, sp):
    on, _ = ss.build_splits(volume, sp)
    off, _ = ss.build_splits(volume, {**sp, "positives_within_candidates": False})
    assert all(pair_set(d.edge_label_index) <= pair_set(d.edge_index) for d in on.values())
    assert not pair_set(off["train"].edge_label_index) <= pair_set(off["train"].edge_index)


# ------------------------------------------------------------ normalization
def test_normalization_uses_train_neurons_only(volume, sp):
    """Starting from globally z-scored features must equal normalizing raw values on train."""
    raw = volume.x[:, :8].double()
    z = volume.clone()
    z.x = volume.x.clone()
    z.x[:, :8] = ((raw - raw.mean(0)) / (raw.std(0) + 1e-6)).float()
    got = ss.build_splits(z, sp)[0]["train"]
    train = raw[got.node_mask]
    expected = (raw - train.mean(0)) / train.std(0)
    assert torch.allclose(got.x[:, :8].double(), expected, atol=1e-4)
    assert torch.equal(got.x[:, 8:], volume.x[:, 8:])  # coordinates untouched


def test_changing_test_neurons_does_not_change_train_features(volume, sp):
    before = ss.build_splits(volume, sp)[0]
    edited = volume.clone()
    edited.x = volume.x.clone()
    edited.x[before["test"].node_mask, :8] *= 100
    after = ss.build_splits(edited, sp)[0]
    mask = before["train"].node_mask
    assert torch.equal(before["train"].x[mask], after["train"].x[mask])


# ------------------------------------------------------------ check_splits catches bad splits
def test_check_splits_accepts_good_split_and_reports_both_distances(splits, sp):
    report = ss.check_splits(splits, sp)
    assert report["min_distance_um_train_test"]["centroid"] >= sp["buffer_nm"] / 1000
    assert report["min_distance_um_train_test"]["soma"] > 0


def test_check_splits_rejects_shared_neurons(splits, sp):
    bad = {**splits, "val": splits["test"]}
    with pytest.raises(AssertionError, match="share neurons"):
        ss.check_splits(bad, sp)


def test_check_splits_rejects_too_small_gap(splits, sp):
    with pytest.raises(AssertionError, match="closer than the buffer"):
        ss.check_splits(splits, {**sp, "buffer_nm": 10 * sp["buffer_nm"]})


def test_check_splits_rejects_duplicates(splits, sp):
    d = splits["test"].clone()
    d.edge_label_index = torch.cat([d.edge_label_index, d.edge_label_index[:, :1].flip(0)], dim=1)
    with pytest.raises(AssertionError, match="duplicate"):
        ss.check_splits({**splits, "test": d}, sp)


# ------------------------------------------------------------ files
@pytest.fixture
def config(volume, sp, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    ids = [f"neuron_{i}" for i in range(volume.x.size(0))]
    torch.save(volume.x, src / "x_features.pt")
    (src / "node_mapping.json").write_text(json.dumps(ids))
    torch.save({"edge_index": volume.edge_index, "node_ids": ids}, src / "euc_graph.pt")
    torch.save({"edge_index": volume.edge_label_index, "node_ids": ids}, src / "synapses.pt")
    return {
        "seed": 0,
        "paths": {"data_dir": str(src), "split_dir": str(tmp_path / "splits"), "model_out": str(tmp_path / "models"),
                  "visualization_output": str(tmp_path / "eval"), "input_nx_graph": "euc_graph"},
        "graph_generation": {"spatial_threshold_nm": 30000, "load_edge_weights": False},
        "spatial_split": {**sp, "labels_path": str(src / "synapses.pt")},
        "architecture": {"hidden_dim": 8, "selected_features": list(range(8)), "use_edge_weights": False},
        "training": {"epochs": 2, "learning_rate": 0.01, "steps_per_epoch": 2, "train_node_sample_size": 3000,
                     "validation_node_sample_size": 3000, "validation_averaging_runs": 1},
        "evaluation": {"test_node_sample_size": 3000, "test_aggregation_runs": 1},
        "baseline": {"max_train_pairs": 1000},
    }


def test_split_never_overwrites_and_leaves_sources_alone(config, tmp_path):
    before = {p.name: p.read_bytes() for p in (tmp_path / "src").iterdir()}
    ss.generate_spatial_masks_and_stitch(config)
    with pytest.raises(FileExistsError):
        ss.generate_spatial_masks_and_stitch(config)
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "src").iterdir()}


def test_failed_check_saves_nothing(config, tmp_path, monkeypatch):
    def fail(*_):
        raise AssertionError("bad split")
    monkeypatch.setattr(ss, "check_splits", fail)
    with pytest.raises(AssertionError, match="bad split"):
        ss.generate_spatial_masks_and_stitch(config)
    assert not (tmp_path / "splits").exists()


def test_stale_split_is_rejected(config):
    ss.generate_spatial_masks_and_stitch(config)
    changed = copy.deepcopy(config)
    changed["spatial_split"]["test_block"] = 1
    with pytest.raises(AssertionError, match="was built with"):
        ss.load_splits(changed)


def test_mislabelled_graph_is_rejected(config):
    config["paths"]["input_nx_graph"] = "adp_graph"
    with pytest.raises(AssertionError, match="load_edge_weights selects"):
        ss.graph_filename(config)


def test_candidate_radius_is_checked(volume):
    ss.check_candidate_radius(volume)
    bad = Data(x=volume.x * 2, edge_index=volume.edge_index)
    with pytest.raises(AssertionError, match="exceeds the radius"):
        ss.check_candidate_radius(bad)


# ------------------------------------------------------------ __main__ wiring
def run_main(config, tmp_path, monkeypatch, *flags):
    from synapse_gnn import __main__ as cli
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["synapse_gnn", "--config", str(path), *flags])
    cli.main()


def test_run_training_receives_val_not_test(config, tmp_path, monkeypatch):
    from synapse_gnn import __main__ as cli
    run_main(config, tmp_path, monkeypatch, "--split_only")
    saved = ss.load_splits(config)
    calls = []
    monkeypatch.setattr(cli, "run_training", lambda model, train, val, *_: calls.append((train, val)) or "ckpt")
    monkeypatch.setattr(cli, "run_full_evaluation", lambda *_: None)
    run_main(config, tmp_path, monkeypatch, "--skip_viz")
    (train, val), = calls
    assert torch.equal(train.node_mask, saved["train"].node_mask)
    assert torch.equal(val.node_mask, saved["val"].node_mask)
    assert not (val.node_mask & saved["test"].node_mask).any()


def test_training_is_unaffected_by_test_data(config, tmp_path, monkeypatch):
    """Stronger than checking the argument: the trained weights don't depend on test at all."""
    from synapse_gnn import __main__ as cli
    monkeypatch.setattr(cli, "run_full_evaluation", lambda *_: None)
    run_main(config, tmp_path, monkeypatch, "--split_only")
    weights = []
    for i in range(2):
        config["paths"]["model_out"] = str(tmp_path / f"models{i}")
        run_main(config, tmp_path, monkeypatch, "--skip_viz")
        weights.append(torch.load(next((tmp_path / f"models{i}").glob("*.pth")), weights_only=True))
        test_file = tmp_path / "splits" / "test_data.pt"
        d = torch.load(test_file, weights_only=False)
        d.x, d.edge_label_index = d.x * 0, d.edge_label_index[:, :1]
        torch.save(d, test_file)
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])


def test_pipeline_end_to_end_and_never_overwrites_results(config, tmp_path, monkeypatch):
    run_main(config, tmp_path, monkeypatch, "--split_only")
    run_main(config, tmp_path, monkeypatch, "--skip_viz")
    assert [p.name for p in (tmp_path / "models").glob("*.pth")] == ["best_model_euc_graph_30000nm.pth"]
    first = (tmp_path / "eval" / "comparison.json").read_text()
    with pytest.raises(FileExistsError):
        run_main(config, tmp_path, monkeypatch, "--skip_viz")
    config["paths"]["visualization_output"] = str(tmp_path / "eval2")
    run_main(config, tmp_path, monkeypatch, "--eval_only", "--skip_viz")
    assert (tmp_path / "eval2" / "comparison.json").read_text() == first  # reproducible


@pytest.mark.parametrize("val_aucs,epochs_run,chosen,reason", [
    ([0.6, 0.9, 0.7], 3, 2, "reached the limit of 3 epochs"),
    ([0.6, 0.9] + [0.8] * 20, 12, 2, "early stopping"),
])
def test_training_log_and_stop_reason(config, volume, tmp_path, monkeypatch, val_aucs, epochs_run, chosen, reason):
    from synapse_gnn.models.gnn import SynapsePredictor
    from synapse_gnn.training import train_engine as te
    scripted = iter(val_aucs)
    monkeypatch.setattr(te, "validate_step", lambda *_, **__: (next(scripted), 0.5, 0.5))
    config["training"]["epochs"] = len(val_aucs)
    (tmp_path / "models").mkdir()
    te.run_training(SynapsePredictor(8, 8, False), volume, volume, config, "cpu")

    with open(tmp_path / "models" / "training_log.csv") as f:
        log = list(csv.DictReader(f))
    assert [float(r["val_roc_auc"]) for r in log] == val_aucs[:epochs_run]
    assert max(int(r["epoch"]) for r in log if r["new_best"] == "1") == chosen
    assert all(float(r["train_loss"]) > 0 and float(r["seconds"]) >= 0 for r in log)
    summary = json.loads((tmp_path / "models" / "training_summary.json").read_text())
    assert (summary["chosen_epoch"], summary["epochs_run"]) == (chosen, epochs_run)
    assert summary["stop_reason"].startswith(reason)


def test_build_data_refuses_to_overwrite_sources(config, tmp_path, monkeypatch):
    with pytest.raises(FileExistsError, match="would overwrite"):
        run_main(config, tmp_path, monkeypatch, "--build_data")
