"""ADP (axon-dendrite proximity) values for neuron pairs, as inputs to the ADP model.

adp_data.pkl holds ADP(a -> b) for ordered pairs: a's axon near b's dendrite. Labels and
scores ignore direction, so every unordered pair gets one value, the sum of both directions.
The model sees

    s(pair)        = log(1 + ADP) / max over train pairs of log(1 + ADP)   (train max only)
    message weight = 1 + s for a synapse message edge whose pair has an ADP value, else exactly 1.0

The message edges are the known synapses, as for the Euclidean model; ADP only adds weights.
"""
from dataclasses import dataclass

import numpy as np
import torch

from synapse_gnn.data.spatial_split import pair_keys


def build_table(adp_dict, node_ids):
    """(keys, values): sorted unordered pair keys, each once, with ADP summed over both directions."""
    index = {k: i for i, k in enumerate(node_ids)}
    n = len(node_ids)
    lens = [len(v) for v in adp_dict.values()]
    total = sum(lens)
    missing = [a for a in adp_dict if a not in index] + [b for v in adp_dict.values() for b in v if b not in index]
    assert not missing, f"{len(missing)} ADP neurons are not in node_ids, e.g. {missing[:3]}"
    src = np.repeat(np.fromiter((index[a] for a in adp_dict), np.int64, len(adp_dict)), lens)
    dst = np.fromiter((index[b] for v in adp_dict.values() for b in v), np.int64, total)
    val = np.fromiter((x for v in adp_dict.values() for x in v.values()), np.float64, total)
    assert (src != dst).all(), "ADP data has a neuron paired with itself"
    assert (val > 0).all(), "ADP values must be positive"
    keys, inverse = np.unique(np.minimum(src, dst) * n + np.maximum(src, dst), return_inverse=True)
    values = np.bincount(inverse, weights=val)  # both directions of a pair land on one key
    return torch.from_numpy(keys), torch.from_numpy(values)


def lookup(keys, values, pairs, n):
    """ADP value of each pair, in either direction; NaN where the pair has none."""
    q = pair_keys(pairs, n)
    i = torch.searchsorted(keys, q).clamp(max=keys.numel() - 1)
    found = keys[i] == q
    out = torch.full(q.shape, float("nan"), dtype=torch.float64)
    out[found] = values[i[found]]
    return out


def train_log_max(keys, values, train_mask, n):
    """max log(1 + ADP) over pairs with both neurons in train. Never looks at val or test."""
    inside = train_mask[keys // n] & train_mask[keys % n]
    assert inside.any(), "no ADP pair inside the train split"
    return float(torch.log1p(values[inside]).max())


def scaled(raw, log_max):
    """s = log(1 + ADP) / train max; NaN stays NaN (no ADP value)."""
    return (torch.log1p(raw) / log_max).float()


def message_weights(raw, log_max):
    """1 + s where the pair has an ADP value, exactly 1.0 where it has none."""
    s = scaled(raw, log_max)
    return torch.where(torch.isnan(s), torch.ones_like(s), 1 + s)


@dataclass
class AdpSplit:
    """ADP inputs for one split, aligned with its tensors.

    msg_weight[i], pos_s[i]: for synapse i of data.edge_label_index (pos_s NaN without ADP).
    cands, cand_s: the candidate edges whose pair has an ADP value, and their s.
    """
    msg_weight: torch.Tensor
    pos_s: torch.Tensor
    cands: torch.Tensor
    cand_s: torch.Tensor


def prepare_split(data, keys, values, log_max):
    n = data.x.size(0)
    pos_raw = lookup(keys, values, data.edge_label_index, n)
    cand_raw = lookup(keys, values, data.edge_index, n)
    shared = ~torch.isnan(cand_raw)
    return AdpSplit(msg_weight=message_weights(pos_raw, log_max), pos_s=scaled(pos_raw, log_max),
                    cands=data.edge_index[:, shared], cand_s=scaled(cand_raw[shared], log_max))
