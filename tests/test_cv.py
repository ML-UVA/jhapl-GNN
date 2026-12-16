"""Cross-validation: fold layout, same test rows for everyone, and the mean/std arithmetic."""
import copy
import json
import subprocess

import numpy as np
import pytest

from synapse_gnn import cv
from synapse_gnn.data import spatial_split as ss


def test_git_state_is_dirty_for_code_and_config_but_not_docs(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       check=True, capture_output=True)
    files = ["synapse_gnn/RESULTS.md", "synapse_gnn/README.md", "synapse_gnn/.gitignore", "config.py",
             "synapse_gnn/cv.py", "synapse_gnn/data/adp.py", "synapse_gnn/config.json", "scripts/x.py",
             "scripts/x.slurm"]
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("v1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "init")
    clean = cv.git_state(str(tmp_path))
    assert "dirty" not in clean and len(clean) == 40

    for f in files:
        (tmp_path / f).write_text("v2\n")
        dirty = cv.git_state(str(tmp_path)).endswith("-dirty")
        assert dirty == (f.endswith((".py", ".json", ".slurm")) and f != "config.py"), f
        git("checkout", "--", f)
    (tmp_path / "synapse_gnn" / "new.py").write_text("untracked\n")
    assert cv.git_state(str(tmp_path)) == clean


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


def test_compare_leaves_out_the_seen_block_and_flags_changed_conclusions():
    # The first model wins clearly in 4 folds; fold 2 alone carries a large loss.
    diff = [[0.01, 0.01], [0.01, 0.01], [-0.2, -0.2], [0.01, 0.01], [0.01, 0.01]]
    c = cv.compare(diff, seen_block=2)
    assert c["all"][0] == pytest.approx(-0.032) and c["unseen"][0] == pytest.approx(0.01)
    assert (c["wins_all"], c["wins_unseen"]) == (4, 4) and c["changes"]  # sign flips
    # Same sign, but fold 2 was the only loss: "wins every fold" holds only without it, so flag it.
    # When neither wins everywhere (3 of 5, 3 of 4), nothing changes.
    c = cv.compare([[0.03, 0.03], [0.03, 0.03], [-0.01, -0.01], [0.03, 0.03], [0.03, 0.03]], 2)
    assert (c["wins_all"], c["wins_unseen"]) == (4, 4) and c["changes"] is True
    c = cv.compare([[0.03, 0.03], [0.03, 0.03], [-0.01, -0.01], [0.03, 0.03], [-0.01, -0.01]], 2)
    assert c["changes"] is False
    assert cv.compare([[0.01, 0.01]] * 5, 2)["changes"] is False
    with pytest.raises(AssertionError, match="not a fold"):
        cv.compare(diff, seen_block=7)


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
    assert "4 unseen folds" in text and text.count("| GNN (dense training) − ") == 4
    assert "PR-AUC lift" in text and "*positive rate*" in text
    roc = np.mean([[r["metrics"]["logistic baseline"]["roc_auc"] for r in row] for row in results], axis=1)
    line = [l for l in text.splitlines() if l.startswith("| logistic baseline |")][1]  # the per-fold table
    assert line.split("|")[-2].strip() == f"{roc.mean():.3f} ± {roc.std(ddof=1):.3f}"
    for row in results:
        for r in row:
            rate = r["metrics"]["random"]["positives"] / r["metrics"]["random"]["rows"]
            assert cv.positive_rate(r) == pytest.approx(rate)
            assert cv.lift(r, "random") == pytest.approx(1.0)
            for m in cv.MODELS:
                assert cv.lift(r, m) == pytest.approx(r["metrics"][m]["pr_auc"] / rate)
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
    bad = json.loads(json.dumps(good))
    bad["metrics"]["random"]["rows"] += 1
    with pytest.raises(AssertionError, match="different rows"):
        cv.positive_rate(bad)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        cv.load_results(finished)
