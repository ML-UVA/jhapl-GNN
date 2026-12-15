"""Scores every candidate pair of a region exactly once, at its real synapse rate.

  * Two folds. Positives and negatives are both split in half at random. While fold f
    is scored, only the positives of the other fold are message edges, so no pair is
    ever scored while it is a message edge, and the synapse rate is unchanged.
  * Both directions. The stored direction of a synapse (pre -> post) is part of the
    label, so a pair's score is max(score(a, b), score(b, a)) for every model.
"""
import torch

from synapse_gnn.data.spatial_split import pair_keys

NUM_FOLDS = 2


# ---------------------------------------------------------------- rows and folds
def build_rows(data):
    """(pairs [2, R], labels [R]): every unordered candidate pair, once, with its label."""
    n = data.x.size(0)
    keys = torch.unique(pair_keys(data.edge_index, n))
    pos_keys = pair_keys(data.edge_label_index, n)
    assert torch.isin(pos_keys, keys).all(), "a synapse is outside the candidate graph"
    labels = torch.isin(keys, pos_keys)
    assert int(labels.sum()) == pos_keys.numel(), "duplicate synapse pairs"
    return torch.stack([keys // n, keys % n]), labels


def assign_folds(labels, seed):
    """Random halves of the positives and, separately, of the negatives."""
    g = torch.Generator().manual_seed(seed)
    fold = torch.empty(labels.numel(), dtype=torch.long)
    for group in (labels, ~labels):
        idx = torch.nonzero(group).view(-1)
        fold[idx[torch.randperm(idx.numel(), generator=g)]] = torch.arange(idx.numel()) % NUM_FOLDS
    return fold


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def score_pairs(model, x, message_edges, pairs, device, chunk=1_000_000, message_weight=None, pair_weight=None):
    """max over both directions of the model's probability for each pair.

    message_weight (one per message edge) and pair_weight (one per pair, the same in both
    directions) are only given for the ADP model; without them this is the Euclidean scorer.
    """
    w = message_weight.to(device) if message_weight is not None else None
    z = model.encode(x, message_edges.to(device), edge_weight=w)
    out = []
    for start in range(0, pairs.size(1), chunk):
        p = pairs[:, start:start + chunk].to(device)
        pw = pair_weight[start:start + chunk].to(device) if pair_weight is not None else None
        out.append(torch.sigmoid(torch.maximum(model.decode(z, p, explicit_weight=pw),
                                               model.decode(z, p.flip(0), explicit_weight=pw))).cpu())
    return torch.cat(out)


def score_gnn(model, data, pairs, fold, cols, device, use_messages=True):
    """Two-fold scores for every row. use_messages=False hides all known synapses from the GNN."""
    model.eval()
    n = data.x.size(0)
    x = data.x[:, cols].to(device)
    row_keys = pair_keys(pairs, n)  # sorted, because build_rows uses torch.unique
    pos = data.edge_label_index
    pos_fold = fold[torch.searchsorted(row_keys, pair_keys(pos, n))]

    scores = torch.full((pairs.size(1),), float("nan"))
    times_scored = torch.zeros(pairs.size(1), dtype=torch.long)
    for f in range(NUM_FOLDS):
        rows = fold == f
        messages = pos[:, pos_fold != f] if use_messages else pos[:, :0]
        assert not torch.isin(pair_keys(messages, n), row_keys[rows]).any(), "scored pair is a message edge"
        scores[rows] = score_pairs(model, x, messages, pairs[:, rows], device)
        times_scored[rows] += 1
    assert (times_scored == 1).all() and torch.isfinite(scores).all(), "a pair was not scored exactly once"
    return scores.numpy()


def score_gnn_adp(model, data, pairs, fold, rows, cols, device, use_messages, pos_msg_weight, row_s):
    """Two-fold scores for the ADP model, on pairs[:, rows] only (the pairs with an ADP value).

    pairs and fold are the region's full rows from build_rows and assign_folds, so the message
    edges for each fold are exactly the ones score_gnn uses for the Euclidean model; each
    message edge carries pos_msg_weight, and the decoder gets row_s, one s per scored row.
    Returns one score per row in `rows`, in order.
    """
    model.eval()
    n = data.x.size(0)
    x = data.x[:, cols].to(device)
    assert row_s.numel() == int(rows.sum()) and not torch.isnan(row_s).any(), "a scored pair has no ADP value"
    row_keys = pair_keys(pairs, n)
    pos = data.edge_label_index
    pos_fold = fold[torch.searchsorted(row_keys, pair_keys(pos, n))]
    sub = torch.nonzero(rows).view(-1)

    scores = torch.full((sub.numel(),), float("nan"))
    times_scored = torch.zeros(sub.numel(), dtype=torch.long)
    for f in range(NUM_FOLDS):
        here = fold[sub] == f
        keep = (pos_fold != f) if use_messages else torch.zeros(pos.size(1), dtype=torch.bool)
        messages = pos[:, keep]
        assert not torch.isin(pair_keys(messages, n), row_keys[sub[here]]).any(), "scored pair is a message edge"
        scores[here] = score_pairs(model, x, messages, pairs[:, sub[here]], device,
                                   message_weight=pos_msg_weight[keep], pair_weight=row_s[here])
        times_scored[here] += 1
    assert (times_scored == 1).all() and torch.isfinite(scores).all(), "a pair was not scored exactly once"
    return scores.numpy()
