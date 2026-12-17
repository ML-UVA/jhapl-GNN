"""Leak-free spatial split: train / val / test come from separate slabs of the volume.

The old split took the k nearest neurons around two seeds 60 um apart. At
35,000 / 15,000 neurons the train cluster contained every test neuron, so every
test synapse was also a training synapse.

Flow: build_splits (pure, no I/O) -> check_splits (asserts) -> save_splits.
Nothing reaches disk unless every check passes, and existing files are never replaced.
"""
import json
import os

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data

from config import INTERMEDIATE_DIR
from synapse_gnn.data.loader import load_pyg_data
from synapse_gnn.data_prep.build_demo_euc_graph import CANDIDATE_RADIUS_NM

SPLITS = ("train", "val", "test")
SPLIT_PAIRS = (("train", "val"), ("train", "test"), ("val", "test"))
REPORT_NAME = "split_report.json"

# Column layout of x_features.pt, written by data_prep/preprocessing.py.
MORPH_COLS = slice(0, 8)
SOMA_COLS = [8, 9, 10]
CENTROID_COLS = [11, 12, 13]
COORD_COLS = {"centroid": CENTROID_COLS, "soma": SOMA_COLS}


def pair_keys(edge_index, n):
    """One int64 key per unordered pair, so (a, b) and (b, a) match."""
    a = torch.minimum(edge_index[0], edge_index[1]).long()
    b = torch.maximum(edge_index[0], edge_index[1]).long()
    return a * n + b


def unique_pairs(edge_index, n):
    """Keep the first copy of each unordered pair (in its stored direction); drop self-loops."""
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    _, first = np.unique(pair_keys(edge_index, n).numpy(), return_index=True)
    return edge_index[:, torch.from_numpy(np.sort(first))]


def assign_roles(x, sp):
    """Role per neuron: 0 train, 1 val, 2 test, -1 dropped inside a buffer.

    Cuts the volume into num_blocks slabs of equal neuron count along its longest
    axis and gives whole slabs to each role. Axis and boundaries come from centroids.

    Each point in buffer_coords (centroid and soma) gets a role from its own position,
    or -1 within buffer_nm / 2 of a boundary between two different roles. A neuron stays
    only if all its points agree. Centroid alone is not enough: a long axon pulls the
    centroid up to hundreds of um from the soma, so two copies of one cell can land in
    different splits. Points in different roles are at least buffer_nm apart along the
    axis, and therefore also in 3D.
    """
    k, val_block, test_block = sp["num_blocks"], sp["val_block"], sp["test_block"]
    assert 0 <= val_block < k and 0 <= test_block < k, "val_block / test_block out of range"
    assert val_block != test_block, "val_block and test_block must differ"
    assert sp["buffer_nm"] > 0, "buffer_nm must be positive"
    assert "centroid" in sp["buffer_coords"], "buffer_coords must include centroid"

    coords = x[:, CENTROID_COLS].double().numpy()
    axis = sp.get("axis")
    if axis is None:
        axis = int(np.argmax(np.ptp(coords, axis=0)))
    bounds = np.quantile(coords[:, axis], np.linspace(0, 1, k + 1)[1:-1])
    role_of_block = np.zeros(k, dtype=np.int64)
    role_of_block[val_block] = 1
    role_of_block[test_block] = 2

    def role_at(a):
        role = role_of_block[np.searchsorted(bounds, a, side="right")]
        for i, bound in enumerate(bounds):
            if role_of_block[i] != role_of_block[i + 1]:
                role[np.abs(a - bound) < sp["buffer_nm"] / 2.0] = -1
        return role

    roles = np.stack([role_at(x[:, COORD_COLS[c]].double().numpy()[:, axis]) for c in sp["buffer_coords"]])
    return np.where((roles == roles[0]).all(axis=0), roles[0], -1), axis


def normalize_on_train(x, train_mask):
    """Z-score the morphology columns with train-neuron statistics only.

    x_features.pt is already z-scored, but with statistics from ALL neurons, so val
    and test leak into it. Z-scoring is linear, so doing it again with train-only
    statistics gives the same result as normalizing the raw values that way.
    """
    x = x.clone()
    morph = x[:, MORPH_COLS].double()
    mean = morph[train_mask].mean(dim=0)
    std = morph[train_mask].std(dim=0)
    assert torch.all(std > 0), "a morphology feature is constant on the train neurons"
    x[:, MORPH_COLS] = ((morph - mean) / std).to(x.dtype)
    return x


def build_splits(data, sp):
    """Returns ({name: Data}, axis). Each Data keeps the global node numbering and a node_mask."""
    n = data.x.size(0)
    role, axis = assign_roles(data.x, sp)
    role = torch.from_numpy(role)

    # One copy per synapse pair, so a pair can't be both a message edge and a target.
    pos = unique_pairs(data.edge_label_index, n)
    cand = data.edge_index
    if sp["positives_within_candidates"]:
        pos = pos[:, torch.isin(pair_keys(pos, n), pair_keys(cand, n))]

    x = normalize_on_train(data.x, role == 0)
    attr = data.edge_attr
    splits = {}
    for r, name in enumerate(SPLITS):
        mask = role == r
        cand_in = mask[cand[0]] & mask[cand[1]]
        pos_in = mask[pos[0]] & mask[pos[1]]
        splits[name] = Data(x=x, edge_index=cand[:, cand_in], edge_label_index=pos[:, pos_in],
                            edge_attr=attr[cand_in] if attr is not None else None, node_mask=mask)
    return splits, axis


def min_distance_nm(x, mask_a, mask_b, cols):
    """Smallest 3D distance between any neuron in mask_a and any neuron in mask_b."""
    coords = x[:, cols].double().numpy()
    dist, _ = cKDTree(coords[mask_a.numpy()]).query(coords[mask_b.numpy()])
    return float(dist.min())


def check_splits(splits, sp):
    """Asserts every guarantee of the split and returns the measured numbers."""
    n = splits["train"].x.size(0)
    report = {}
    keys = {}
    for name, d in splits.items():
        pos, cand = pair_keys(d.edge_label_index, n), pair_keys(d.edge_index, n)
        assert d.node_mask.any(), f"{name} has no neurons"
        assert pos.numel() > 0 and cand.numel() > 0, f"{name} has no synapses or no candidates"
        assert d.node_mask[d.edge_index].all() and d.node_mask[d.edge_label_index].all(), \
            f"{name} has an edge that leaves its region"
        assert pos.unique().numel() == pos.numel(), f"{name} has duplicate synapse pairs"
        cand = cand.unique()
        pos_in_cand = int(torch.isin(pos, cand).sum())
        if sp["positives_within_candidates"]:
            assert pos_in_cand == pos.numel(), f"{name} has a synapse outside the candidate graph"
        keys[name] = (pos, cand)
        report[name] = {"neurons": int(d.node_mask.sum()), "synapse_pairs": pos.numel(),
                        "candidate_pairs": cand.numel(),
                        "synapse_rate_among_candidates": pos_in_cand / cand.numel()}

    for a, b in SPLIT_PAIRS:
        assert not (splits[a].node_mask & splits[b].node_mask).any(), f"{a} and {b} share neurons"
        assert not torch.isin(keys[a][0], keys[b][0]).any(), f"{a} and {b} share synapse pairs"
        assert not torch.isin(keys[a][1], keys[b][1]).any(), f"{a} and {b} share candidate pairs"
        x, ma, mb = splits[a].x, splits[a].node_mask, splits[b].node_mask
        dist = {c: min_distance_nm(x, ma, mb, cols) for c, cols in COORD_COLS.items()}
        for c in sp["buffer_coords"]:
            assert dist[c] >= sp["buffer_nm"], f"{a} and {b} {c}s are closer than the buffer"
        report[f"min_distance_um_{a}_{b}"] = {c: d / 1000 for c, d in dist.items()}
    return report


def refuse_overwrite(split_dir):
    for name in [f"{s}_data.pt" for s in SPLITS] + [REPORT_NAME]:
        path = os.path.join(split_dir, name)
        if os.path.exists(path):
            raise FileExistsError(f"{path} already exists. Set paths.split_dir to a new folder.")


def graph_filename(config):
    """Graph file to load. Fails if the config labels the run as a different graph."""
    name = "adp_graph" if config["graph_generation"].get("load_edge_weights", False) else "euc_graph"
    label = config["paths"]["input_nx_graph"]
    assert label == name, f"input_nx_graph is '{label}' but load_edge_weights selects '{name}'"
    return f"{name}.pt"


def check_candidate_radius(data, chunk=5_000_000):
    """Longest soma-to-soma candidate edge. Asserts the documented 100 um radius."""
    soma = data.x[:, SOMA_COLS].double()
    longest = max(float((soma[src] - soma[dst]).norm(dim=1).max())
                  for src, dst in data.edge_index.split(chunk, dim=1))
    assert longest <= CANDIDATE_RADIUS_NM + 1, f"candidate edge of {longest:.0f} nm exceeds the radius"
    return longest


def generate_spatial_masks_and_stitch(config):
    """Reads the sources from paths.data_dir and writes the three splits to paths.split_dir."""
    sp, split_dir = config["spatial_split"], config["paths"]["split_dir"]
    refuse_overwrite(split_dir)
    labels_path = sp.get("labels_path") or str(INTERMEDIATE_DIR / "synapses.pt")
    data = load_pyg_data(config["paths"]["data_dir"], graph_filename=graph_filename(config),
                         labels_path=labels_path)
    longest = check_candidate_radius(data)

    splits, axis = build_splits(data, sp)
    n = data.x.size(0)
    report = {"spatial_split": sp, "axis": axis, "neurons_total": n,
              "longest_candidate_edge_um": longest / 1000,
              "neurons_dropped_in_buffers": n - sum(int(d.node_mask.sum()) for d in splits.values())}
    report.update(check_splits(splits, sp))

    os.makedirs(split_dir, exist_ok=True)
    for name, d in splits.items():
        torch.save(d, os.path.join(split_dir, f"{name}_data.pt"))
    with open(os.path.join(split_dir, REPORT_NAME), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def load_splits(config):
    """Loads the saved splits. Fails if they were built with different split settings."""
    split_dir = config["paths"]["split_dir"]
    with open(os.path.join(split_dir, REPORT_NAME)) as f:
        built_with = json.load(f)["spatial_split"]
    assert built_with == config["spatial_split"], \
        f"{split_dir} was built with {built_with}, but the config asks for {config['spatial_split']}"
    return {s: torch.load(os.path.join(split_dir, f"{s}_data.pt"), weights_only=False) for s in SPLITS}
