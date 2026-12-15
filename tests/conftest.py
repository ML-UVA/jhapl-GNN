import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BUFFER_NM = 50_000
RADIUS_NM = 100_000


@pytest.fixture
def sp():
    return {"num_blocks": 5, "val_block": 3, "test_block": 2, "buffer_nm": BUFFER_NM, "buffer_coords": ["centroid", "soma"],
            "axis": None, "positives_within_candidates": True}


@pytest.fixture(scope="session")
def volume():
    """3,000 neurons in a box shaped like the real volume, with the real data's defects:
    duplicate synapses, synapses stored in both directions, and synapses longer than the
    candidate radius. Somas sit away from centroids, as in the real data."""
    rng = np.random.default_rng(0)
    n = 3000
    centroid = rng.uniform(0, [1_400_000, 900_000, 500_000], size=(n, 3))
    soma = centroid + rng.normal(0, 20_000, size=(n, 3))
    x = torch.tensor(np.hstack([rng.gamma(2, 1, size=(n, 8)), soma, centroid]), dtype=torch.float)

    near = cKDTree(soma).query_pairs(RADIUS_NM, output_type="ndarray").T
    near = torch.from_numpy(near).long()
    cand = torch.cat([near, near.flip(0)], dim=1)
    inside = near[:, torch.from_numpy(rng.choice(near.size(1), 3000, replace=False))]
    far = torch.from_numpy(rng.integers(0, n, size=(2, 3000)))
    pos = torch.cat([inside, inside[:, :500], inside[:, 500:1000].flip(0), far], dim=1)
    return Data(x=x, edge_index=cand, edge_label_index=pos)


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
                     "variant": "sampled", "targets_per_step": 50},
        "cv": {"out_dir": str(tmp_path / "cv"), "seeds": [0, 1], "seen_test_block": 2},
        "evaluation": {"test_node_sample_size": 3000, "test_aggregation_runs": 1},
        "baseline": {"max_train_pairs": 1000},
    }
