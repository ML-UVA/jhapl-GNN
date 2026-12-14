"""Cross-validation: fold layout, same test rows for everyone, and the mean/std arithmetic."""
import copy
import json

import numpy as np
import pytest

from synapse_gnn import cv
from synapse_gnn.data import spatial_split as ss


def test_every_block_is_tested_once_and_val_never_equals_test(config):
    blocks = [cv.fold_config(config, f)["spatial_split"] for f in range(5)]
    assert sorted(b["test_block"] for b in blocks) == sorted(b["val_block"] for b in blocks) == [0, 1, 2, 3, 4]
    assert all(b["test_block"] != b["val_block"] for b in blocks)


def test_fold_config_does_not_change_the_base_config(config):
    before = copy.deepcopy(config)
    cv.fold_config(config, 4, seed=2, variant="dense")
    assert config == before


def test_spread_separates_folds_from_seeds():
    folds_differ = [[1, 1], [2, 2], [3, 3]]
    assert cv.spread(folds_differ) == pytest.approx((2, 1, 0))
    seeds_differ = [[1, 3], [1, 3], [1, 3]]
    assert cv.spread(seeds_differ) == pytest.approx((2, 0, np.sqrt(2)))


@pytest.fixture
def finished(config, monkeypatch):
    """A full tiny CV: 5 folds x 2 seeds, on a fake clean commit."""
    monkeypatch.setattr(cv, "git_state", lambda: "abc1234")
    for fold in range(5):
        ss.generate_spatial_masks_and_stitch(cv.fold_config(config, fold))
        for seed in config["cv"]["seeds"]:
            cv.run(config, fold, seed, "cpu")
    return config


def test_cv_end_to_end(finished, tmp_path):
    results = cv.load_results(finished)
    for row in results:
        for r in row:
            assert set(r["metrics"]) == set(cv.MODELS) and len(cv.MODELS) == 7
            assert len({(m["rows"], m["positives"]) for m in r["metrics"].values()}) == 1
            assert r["metrics"]["random"]["pr_auc"] == pytest.approx(r["metrics"]["random"]["random_pr_auc"])
    assert len({row[0]["test_rows_sha256"] for row in results}) == 5  # folds do test different rows

    text = cv.report(finished)
    assert all(m in text for m in cv.MODELS)
    with pytest.raises(FileExistsError):
        cv.report(finished)
    with pytest.raises(FileExistsError):
        cv.run(finished, 0, 0, "cpu")

    path = tmp_path / "cv" / "fold0" / "seed1" / "result.json"
    good = json.loads(path.read_text())
    for key, value, message in (("test_rows_sha256", "other", "different test rows"),
                                ("commit", "abc1234-dirty", "different code")):
        path.write_text(json.dumps({**good, key: value}))
        with pytest.raises(AssertionError, match=message):
            cv.load_results(finished)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        cv.load_results(finished)
