"""scripts/feature_importance.py: only the chosen column of test neurons moves; runs and report are safe."""
import importlib.util
import json

import pytest
import torch

from synapse_gnn import cv
from synapse_gnn.data import spatial_split as ss

spec = importlib.util.spec_from_file_location("feature_importance", "scripts/feature_importance.py")
fi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fi)


def test_permutation_moves_one_column_of_test_neurons_only():
    x = torch.arange(60, dtype=torch.float).reshape(10, 6)
    mask = torch.tensor([0, 1, 1, 0, 1, 1, 0, 1, 1, 0], dtype=torch.bool)
    out = fi.permute_test_neurons(x, mask, 2, torch.Generator().manual_seed(0))
    assert torch.equal(x, torch.arange(60, dtype=torch.float).reshape(10, 6))  # input untouched
    assert torch.equal(out[~mask], x[~mask])                                   # other neurons untouched
    assert torch.equal(out[:, [0, 1, 3, 4, 5]], x[:, [0, 1, 3, 4, 5]])         # other columns untouched
    assert torch.equal(out[mask, 2].sort().values, x[mask, 2].sort().values)   # same values, shuffled
    assert not torch.equal(out[mask, 2], x[mask, 2])


def test_feature_importance_run_and_report(config, volume, tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "git_state", lambda: "abc1234")
    out = str(tmp_path / "fi")
    for fold in range(5):
        ss.generate_spatial_masks_and_stitch(cv.fold_config(config, fold))
        for seed in config["cv"]["seeds"]:
            cv.run(config, fold, seed, "cpu")
            fi.run(config, fold, seed, out, "cpu")
    r = json.load(open(f"{out}/fold0_seed0.json"))
    assert abs(r["base_pr_auc"] - r["recorded_pr_auc"]) < 1e-9  # CPU: the re-score is exact
    assert set(r["drops"]) == set(fi.FEATURES) and all(len(v) == fi.REPEATS for v in r["drops"].values())
    # run() shuffles a shallow copy of the test Data; the original must keep its features
    import copy
    test = ss.load_splits(cv.fold_config(config, 0))["test"]
    before = test.x.clone()
    shuffled = copy.copy(test)
    shuffled.x = fi.permute_test_neurons(test.x, test.node_mask, 1, torch.Generator().manual_seed(0))
    assert torch.equal(test.x, before) and not torch.equal(shuffled.x, before)

    text = fi.report(config, out)
    assert all(f"| {name} |" in text for name in fi.FEATURES) and "Largest:" in text
    with pytest.raises(FileExistsError):
        fi.report(config, out)
    with pytest.raises(AssertionError, match="never overwritten"):
        fi.run(config, 0, 0, out, "cpu")


def test_feature_importance_refuses_a_checkpoint_that_does_not_reproduce(config, volume, tmp_path):
    out = str(tmp_path / "fi")
    ss.generate_spatial_masks_and_stitch(cv.fold_config(config, 0))
    cv.run(config, 0, 0, "cpu")
    path = f"{config['cv']['out_dir']}/fold0/seed0/result.json"
    recorded = json.load(open(path))
    recorded["metrics"][cv.NAMES["dense"]]["pr_auc"] += 0.0021
    json.dump(recorded, open(path, "w"))
    with pytest.raises(AssertionError, match="does not match its recorded"):
        fi.run(config, 0, 0, out, "cpu")


def test_feature_importance_report_refuses_mixed_commits(config, volume, tmp_path, monkeypatch):
    out = str(tmp_path / "fi")
    for fold in range(5):
        ss.generate_spatial_masks_and_stitch(cv.fold_config(config, fold))
        for seed in config["cv"]["seeds"]:
            monkeypatch.setattr(cv, "git_state", lambda: "abc1234")
            cv.run(config, fold, seed, "cpu")
            monkeypatch.setattr(cv, "git_state", lambda: "abc1234" if fold else "def5678")
            fi.run(config, fold, seed, out, "cpu")
    with pytest.raises(AssertionError, match="different code"):
        fi.report(config, out)
