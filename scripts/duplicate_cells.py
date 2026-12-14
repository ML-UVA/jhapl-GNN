"""Counts probable duplicate cells: two neuron IDs whose somas are within 1 um.

    python scripts/duplicate_cells.py <split_dir>

Only measures. A soma is about 10 um wide, so two somas this close are most likely one
cell stored under two IDs. A synapse may then be recorded under only one of them.
"""
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

MAX_SOMA_GAP_NM = 1000


def main(split_dir):
    splits = {s: torch.load(f"{split_dir}/{s}_data.pt", weights_only=False) for s in ("train", "val", "test")}
    soma = splits["train"].x[:, 8:11].double().numpy()
    pairs = cKDTree(soma).query_pairs(MAX_SOMA_GAP_NM, output_type="ndarray")
    print(f"whole volume: {len(pairs)} duplicate pairs, {len(np.unique(pairs))} neurons involved")
    within = 0
    for name, d in splits.items():
        mask = d.node_mask.numpy()
        inside = pairs[mask[pairs].all(axis=1)]
        within += len(inside)
        dup = np.zeros(len(mask), dtype=bool)
        dup[inside.ravel()] = True
        line = f"{name:5s}: {len(inside)} duplicate pairs, {dup.sum()} of {mask.sum():,} neurons"
        for label, edges in (("synapse", d.edge_label_index), ("candidate", d.edge_index)):
            e = np.unique(np.sort(edges.numpy(), axis=0), axis=1)
            hit = int(dup[e].any(axis=0).sum())
            line += f" | {label} pairs touching one: {hit:,} of {e.shape[1]:,} ({hit / e.shape[1]:.2%})"
        print(line)
    kept = np.any([d.node_mask.numpy() for d in splits.values()], axis=0)
    print(f"pairs across two splits: {int(kept[pairs].all(axis=1).sum()) - within}")


if __name__ == "__main__":
    main(sys.argv[1])
