"""Re-measures a saved split without using any code from synapse_gnn.

    python scripts/verify_split.py <split_dir> <buffer_nm>

Shares no helper with spatial_split.py on purpose, so a bug there can't hide here.
Exits with an error if any overlap is not zero or any centroid or soma gap is below the buffer.
"""
import sys
from itertools import combinations

import numpy as np
import torch
from sklearn.neighbors import KDTree


def unordered(edge_index):
    """Unique rows (low, high), one per unordered pair."""
    return np.unique(np.sort(edge_index.numpy().T, axis=1), axis=0)


def shared_rows(a, b):
    return len(a) + len(b) - len(np.unique(np.vstack([a, b]), axis=0))


def main(split_dir, buffer_nm):
    neurons, synapses, candidates, coords = {}, {}, {}, {}
    ok = True
    for s in ("train", "val", "test"):
        d = torch.load(f"{split_dir}/{s}_data.pt", weights_only=False)
        synapses[s], candidates[s] = unordered(d.edge_label_index), unordered(d.edge_index)
        # Every neuron the split touches: its mask plus any endpoint of any edge.
        neurons[s] = np.unique(np.concatenate([np.flatnonzero(d.node_mask.numpy()),
                                               synapses[s].ravel(), candidates[s].ravel()]))
        coords[s] = d.x[neurons[s], 8:14].double().numpy()
        inside = shared_rows(synapses[s], candidates[s])
        ok &= len(synapses[s]) == d.edge_label_index.size(1) and inside == len(synapses[s])
        print(f"{s:5s} neurons {len(neurons[s]):,} | synapse pairs {len(synapses[s]):,} "
              f"(duplicates {d.edge_label_index.size(1) - len(synapses[s])}, outside candidates "
              f"{len(synapses[s]) - inside}) | candidate pairs {len(candidates[s]):,} | "
              f"synapse rate {inside / len(candidates[s]):.3%}")
    for a, b in combinations(neurons, 2):
        overlap = (len(np.intersect1d(neurons[a], neurons[b])), shared_rows(synapses[a], synapses[b]),
                   shared_rows(candidates[a], candidates[b]))
        soma, centroid = (KDTree(coords[a][:, c]).query(coords[b][:, c])[0].min()
                          for c in (slice(0, 3), slice(3, 6)))
        ok &= overlap == (0, 0, 0) and min(centroid, soma) >= buffer_nm
        print(f"{a}/{b}: shared neurons {overlap[0]}, synapse pairs {overlap[1]}, candidate pairs {overlap[2]} | "
              f"min distance um: centroid {centroid / 1000:.2f}, soma {soma / 1000:.2f}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], float(sys.argv[2])))
