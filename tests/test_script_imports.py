"""The Slurm wrappers can import synapse_gnn when they run a script under scripts/.

`python scripts/X.py` puts scripts/ on the import path, not the repo root, so a script that
imports synapse_gnn fails unless the wrapper exports PYTHONPATH (job 7176730 failed this way;
running the script with runpy inside pytest did not catch it, because pytest already has the
root on the path). Each test runs the wrapper's own setup lines (everything before its "$PY"
call) in bash from the repo root, as sbatch does, then runs the script in a fresh interpreter
from a directory outside the repo. --help exits right after the imports.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WRAPPERS = [("scripts/negative_noise.slurm", "scripts/negative_noise.py"),
            ("scripts/feature_importance.slurm", "scripts/feature_importance.py")]


def setup_lines(slurm):
    lines = (ROOT / slurm).read_text().splitlines()
    call = next(i for i, line in enumerate(lines) if line.startswith('"$PY"'))
    return lines[:call]


def run_from_elsewhere(setup, script, elsewhere):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    body = "\n".join(setup + [f'cd "{elsewhere}"', f'exec "{sys.executable}" "{ROOT / script}" --help'])
    return subprocess.run(["bash", "-c", body], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("slurm,script", WRAPPERS)
def test_wrapper_lets_the_script_import_synapse_gnn(slurm, script, tmp_path):
    assert not (tmp_path / "synapse_gnn").exists()
    done = run_from_elsewhere(setup_lines(slurm), script, tmp_path)
    assert done.returncode == 0, done.stderr
    assert "usage:" in done.stdout


@pytest.mark.parametrize("slurm,script", WRAPPERS)
def test_without_the_export_the_script_cannot_import(slurm, script, tmp_path):
    """Control: the check above would have caught job 7176730's failure."""
    setup = [line for line in setup_lines(slurm) if not line.startswith("export PYTHONPATH")]
    done = run_from_elsewhere(setup, script, tmp_path)
    assert done.returncode != 0
    assert "No module named 'synapse_gnn'" in done.stderr
