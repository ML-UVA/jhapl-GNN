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
def score_pairs(model, x, message_edges, pairs, device, chunk=1_000_000):
    """max over both directions of the model's probability for each pair."""
    z = model.encode(x, message_edges.to(device))
    out = []
    for start in range(0, pairs.size(1), chunk):
        p = pairs[:, start:start + chunk].to(device)
        out.append(torch.sigmoid(torch.maximum(model.decode(z, p), model.decode(z, p.flip(0)))).cpu())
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
