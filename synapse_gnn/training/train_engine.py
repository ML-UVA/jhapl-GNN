import csv
import json
import os
import time
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from synapse_gnn.data.spatial_split import pair_keys
from synapse_gnn.evaluation.scoring import assign_folds, build_rows, score_gnn, score_gnn_adp

VARIANTS = ("sampled", "dense", "no_messages")
ADP_VARIANTS = ("adp", "adp_no_messages")  # trained by synapse_gnn.adp_cv, never by cv.py
EVAL_SEED = 0  # fixes which pairs are in which scoring fold; independent of the training seed

def get_random_subgraph(edge_index_cpu, candidates_cpu, num_nodes_total, weights_cpu=None, sample_size=6000):
    node_mask = torch.zeros(num_nodes_total, dtype=torch.bool)
    perm = torch.randperm(num_nodes_total)[:int(sample_size)]
    node_mask[perm] = True
    dense_map = torch.full((num_nodes_total,), -1, dtype=torch.long)
    dense_map[perm] = torch.arange(len(perm))
    
    row, col = edge_index_cpu
    edge_mask = node_mask[row] & node_mask[col]
    local_edge_index = torch.stack([dense_map[edge_index_cpu[0, edge_mask]], dense_map[edge_index_cpu[1, edge_mask]]], dim=0)
    
    c_row, c_col = candidates_cpu
    cand_mask = node_mask[c_row] & node_mask[c_col]
    local_candidates = torch.stack([dense_map[candidates_cpu[0, cand_mask]], dense_map[candidates_cpu[1, cand_mask]]], dim=0)
    
    if weights_cpu is not None:
        if local_candidates.size(1) > 0 and local_edge_index.size(1) > 0:
            local_cand_weights = weights_cpu[cand_mask]
            max_node = sample_size
            hash_cands = local_candidates[0] * max_node + local_candidates[1]
            hash_pos = local_edge_index[0] * max_node + local_edge_index[1]
            
            sort_idx = torch.argsort(hash_cands)
            sorted_hash_cands = hash_cands[sort_idx]
            sorted_weights = local_cand_weights[sort_idx]
            
            idx = torch.searchsorted(sorted_hash_cands, hash_pos)
            idx = idx.clamp(0, len(sorted_hash_cands) - 1)
            
            valid_match = sorted_hash_cands[idx] == hash_pos
            local_weights = torch.ones(local_edge_index.size(1), dtype=torch.float32)
            local_weights[valid_match] = sorted_weights[idx[valid_match]]
        else:
            local_weights = torch.ones(local_edge_index.size(1), dtype=torch.float32)
            local_cand_weights = torch.ones(local_candidates.size(1), dtype=torch.float32) 
    else:
        local_weights = None
        local_cand_weights = None
        
    return local_edge_index, local_candidates, perm, local_weights, local_cand_weights

def train_step(model, x_global, edge_index_train, cands_train, optimizer, device, weights_train=None, node_sample_size=6000):
    model.train()
    optimizer.zero_grad()
    num_nodes = x_global.size(0)
    
    local_edge_index, local_candidates, node_indices, local_weights, local_cand_weights = get_random_subgraph(
        edge_index_train, cands_train, num_nodes, weights_train, node_sample_size)
    if local_edge_index.size(1) < 2: return 0.0
    
    local_edge_index, local_candidates = local_edge_index.to(device), local_candidates.to(device)
    batch_x = x_global[node_indices].to(device)
    if local_weights is not None: local_weights = local_weights.to(device)
    if local_cand_weights is not None: local_cand_weights = local_cand_weights.to(device)
    
    num_edges = local_edge_index.size(1)
    perm = torch.randperm(num_edges, device=device)
    split_idx = int(num_edges * 0.5)
    
    msg_edges, target_edges = local_edge_index[:, perm[split_idx:]], local_edge_index[:, perm[:split_idx]]
    msg_weights = local_weights[perm[split_idx:]] if local_weights is not None else None

    z = model.encode(batch_x, msg_edges, edge_weight=msg_weights)
    
    pos_src, pos_dst = target_edges[0], target_edges[1]
    num_pos = pos_src.size(0)
    num_cands = local_candidates.size(1)
    
    pos_weights_target, neg_weights_target = None, None
    if local_weights is not None:
        pos_weights_target = local_weights[perm[:split_idx]][:num_pos]
    
    if num_cands > num_pos:
        cand_perm = torch.randperm(num_cands, device=device)[:num_pos]
        neg_src, neg_dst = local_candidates[0, cand_perm], local_candidates[1, cand_perm]
        if local_cand_weights is not None:
            neg_weights_target = local_cand_weights[cand_perm].to(device)
    elif num_cands > 0:
        neg_src, neg_dst, num_pos = local_candidates[0], local_candidates[1], num_cands
        pos_src, pos_dst = pos_src[:num_pos], pos_dst[:num_pos]
        if local_cand_weights is not None:
            neg_weights_target = local_cand_weights.to(device)
            pos_weights_target = pos_weights_target[:num_pos] if pos_weights_target is not None else None
    else:
        neg_src = neg_dst = torch.randint(0, node_indices.size(0), (num_pos,), device=device)
        if local_cand_weights is not None: neg_weights_target = torch.zeros(num_pos, device=device) 
    
    target_weights = torch.cat([pos_weights_target, neg_weights_target]) if pos_weights_target is not None and neg_weights_target is not None else None
    target_edges = torch.cat([torch.stack([pos_src, pos_dst], dim=0), torch.stack([neg_src, neg_dst], dim=0)], dim=1)
    
    preds = model.decode(z, target_edges, explicit_weight=target_weights)
    targets = torch.cat([torch.ones(num_pos, device=device), torch.zeros(num_pos, device=device)])    
    loss = F.binary_cross_entropy_with_logits(preds, targets)
    loss.backward(); optimizer.step()
    return loss.item()

def negative_noise(negatives, pos, messages, n):
    """(known, message, drawn): how many drawn negatives are known train synapses, how many are
    this step's message edges, and how many were drawn. Only counts; never changes the draw."""
    keys = pair_keys(negatives, n)
    return (int(torch.isin(keys, pair_keys(pos, n)).sum()), int(torch.isin(keys, pair_keys(messages, n)).sum()),
            keys.numel())

def full_region_step(model, x, pos, cands, optimizer, num_targets, use_messages, noise=None):
    """One step on ALL train neurons, set up exactly like the evaluation.

    A random half of the train synapses are message edges and the targets come from
    the other half, so a neuron has as many message edges as it will have when scored.
    use_messages=False draws the same batches but hides every synapse from the model.
    """
    model.train()
    optimizer.zero_grad()
    perm = torch.randperm(pos.size(1), device=pos.device)
    half = pos.size(1) // 2
    messages = pos[:, perm[half:]] if use_messages else pos[:, :0]
    target_pos = pos[:, perm[:half][:num_targets]]
    k = target_pos.size(1)
    # Like train_step, negatives are random candidates, so about 1.6% of them are real synapses.
    target_neg = cands[:, torch.randint(cands.size(1), (k,), device=cands.device)]
    if noise is not None:
        noise.append(negative_noise(target_neg, pos, messages, x.size(0)))

    z = model.encode(x, messages)
    logits = model.decode(z, torch.cat([target_pos, target_neg], dim=1))
    labels = torch.cat([torch.ones(k, device=x.device), torch.zeros(k, device=x.device)])
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    optimizer.step()
    return loss.item()

def adp_region_step(model, x, pos, adp, optimizer, num_targets, use_messages, noise=None):
    """full_region_step for the ADP model (option ii).

    The message edges are drawn exactly as in full_region_step (a random half of the train
    synapses), each weighted by adp.msg_weight (1 + s, or 1.0 without an ADP value). Targets
    are the other half's synapses that have an ADP value, and negatives are candidates that
    have one, so every target gets its s in the decoder.
    """
    model.train()
    optimizer.zero_grad()
    perm = torch.randperm(pos.size(1), device=pos.device)
    half = pos.size(1) // 2
    msg_idx = perm[half:] if use_messages else perm[:0]
    target_idx = perm[:half]
    target_idx = target_idx[~torch.isnan(adp.pos_s[target_idx])][:num_targets]
    k = target_idx.numel()
    neg_idx = torch.randint(adp.cands.size(1), (k,), device=pos.device)
    target_s = torch.cat([adp.pos_s[target_idx], adp.cand_s[neg_idx]])
    assert not torch.isnan(target_s).any(), "a training target has no ADP value"
    if noise is not None:
        noise.append(negative_noise(adp.cands[:, neg_idx], pos, pos[:, msg_idx], x.size(0)))

    z = model.encode(x, pos[:, msg_idx], edge_weight=adp.msg_weight[msg_idx])
    logits = model.decode(z, torch.cat([pos[:, target_idx], adp.cands[:, neg_idx]], dim=1), explicit_weight=target_s)
    labels = torch.cat([torch.ones(k, device=x.device), torch.zeros(k, device=x.device)])
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    optimizer.step()
    return loss.item()

def checkpoint_path(train_data, config):
    """Where run_training saves the best model, named after the graph it was trained on."""
    graph_type = config["paths"]["input_nx_graph"]
    weight_tag = "_with_continuous_weights" if train_data.edge_attr is not None else ""
    if config["training"].get("variant") in ADP_VARIANTS:
        weight_tag = "_adp_weights"
    thresh_nm = config["graph_generation"]["spatial_threshold_nm"]
    return os.path.join(config["paths"]["model_out"], f"best_model_{graph_type}{weight_tag}_{thresh_nm}nm.pth")

def run_training(model, train_data, val_data, config, device, adp=None):
    """
    Trains on train_data. val_data picks the checkpoint and triggers early stopping,
    so it must never be the test split.

    training.variant chooses the training setup:
      sampled      random 8,000-neuron subgraphs of the whole volume (the original setup).
                   Message edges per neuron are about 9x sparser than at evaluation.
      dense        all train neurons, with evaluation-like density (full_region_step).
      no_messages  same batches as dense, but the model never sees a synapse.
      adp / adp_no_messages  dense with ADP weights (adp_region_step); needs adp, a dict of
                   AdpSplit for "train" and "val". Val is scored on pairs with an ADP value only.

    The checkpoint with the highest val PR-AUC over every val candidate pair (real synapse
    rate) wins. Writes training_log.csv and training_summary.json next to the checkpoint.
    """
    cfg = config["training"]
    variant = cfg["variant"]
    assert variant in VARIANTS + ADP_VARIANTS, f"unknown training.variant '{variant}'"
    is_adp = variant in ADP_VARIANTS
    assert is_adp == (adp is not None), "ADP variants need adp inputs, and only they take them"
    use_messages = variant not in ("no_messages", "adp_no_messages")
    cols = config["architecture"]["selected_features"]
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    x = train_data.x[:, cols].to(device)
    weights = train_data.edge_attr.squeeze(-1) if train_data.edge_attr is not None else None

    noise = []  # (known, message, drawn) per step, for the region steps; sampled does not log it
    if variant == "sampled":
        def step():
            return train_step(model, x, train_data.edge_label_index, train_data.edge_index, optimizer, device,
                              weights_train=weights, node_sample_size=cfg["train_node_sample_size"])
    elif is_adp:
        assert weights is None, "ADP weights come from adp, not edge_attr"
        pos = train_data.edge_label_index.to(device)
        train_adp = type(adp["train"])(**{k: v.to(device) for k, v in vars(adp["train"]).items()})

        def step():
            return adp_region_step(model, x, pos, train_adp, optimizer, cfg["targets_per_step"], use_messages,
                                   noise=noise)
    else:
        assert weights is None, f"variant '{variant}' does not use edge weights"
        pos, cands = train_data.edge_label_index.to(device), train_data.edge_index.to(device)

        def step():
            return full_region_step(model, x, pos, cands, optimizer, cfg["targets_per_step"], use_messages,
                                    noise=noise)

    # Fixed rows and folds: every epoch, model and seed is validated on the same task.
    val_pairs, val_labels = build_rows(val_data)
    val_fold = assign_folds(val_labels, EVAL_SEED)
    val_y = val_labels.numpy()
    if is_adp:
        val_rows, val_s = adp_rows(adp["val"], val_data, val_pairs)
        val_y = val_y[val_rows.numpy()]

        def score_val():
            return score_gnn_adp(model, val_data, val_pairs, val_fold, val_rows, cols, device, use_messages,
                                 adp["val"].msg_weight, val_s)
    else:
        def score_val():
            return score_gnn(model, val_data, val_pairs, val_fold, cols, device, use_messages)

    model_path = checkpoint_path(train_data, config)
    model_out = config["paths"]["model_out"]
    log_path = os.path.join(model_out, "training_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_roc_auc", "val_pr_auc", "seconds", "new_best"])

    best_pr_auc, best_epoch, patience_counter, patience_limit = 0.0, None, 0, 10
    stop_reason = f"reached the limit of {cfg['epochs']} epochs"
    train_start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.perf_counter()
        loss = sum(step() for _ in range(cfg["steps_per_epoch"])) / cfg["steps_per_epoch"]
        scores = score_val()
        roc_auc, pr_auc = roc_auc_score(val_y, scores), average_precision_score(val_y, scores)
        is_best = pr_auc > best_pr_auc
        seconds = time.perf_counter() - epoch_start
        print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val ROC-AUC: {roc_auc:.4f} | Val PR-AUC: {pr_auc:.4f}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, loss, roc_auc, pr_auc, round(seconds, 2), int(is_best)])

        if is_best:
            best_pr_auc, best_epoch, patience_counter = pr_auc, epoch, 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                stop_reason = f"early stopping: val PR-AUC did not improve for {patience_limit} epochs"
                break

    assert best_epoch is not None, "no epoch produced a score, so no checkpoint was saved"
    summary = {"variant": variant, "chosen_epoch": best_epoch, "chosen_by": "highest real-rate val PR-AUC",
               "val_pr_auc": float(best_pr_auc), "epochs_run": epoch, "stop_reason": stop_reason,
               "training_seconds": round(time.perf_counter() - train_start, 1)}
    if noise:
        # Negatives are drawn without removing known synapses; these shares say how often that happened.
        known, message, drawn = (sum(c) for c in zip(*noise))
        summary.update(negatives_drawn=drawn, negatives_known_synapse_share=known / drawn,
                       negatives_message_edge_share=message / drawn)
    with open(os.path.join(model_out, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return model_path


def adp_rows(adp_split, data, pairs):
    """(rows, s): which of a region's full rows have an ADP value, and their s, in row order."""
    n = data.x.size(0)
    keys = pair_keys(adp_split.cands, n)
    order = torch.argsort(keys)
    keys, s = keys[order], adp_split.cand_s[order]
    q = pair_keys(pairs, n)
    i = torch.searchsorted(keys, q).clamp(max=max(keys.numel() - 1, 0))
    rows = keys[i] == q
    return rows, s[i[rows]]
