"""Share of Euclidean training negatives that were known synapses or current message edges.

The cap-150 runs (commit adb40ae) did not log this, so it is computed afterwards. Two numbers
per run, for the dense and no-message variants (the sampled variant draws differently and is left out):

  expected  exact expectation of full_region_step's uniform draw: the share of train candidate
            edges that are known synapses, times the share of synapses that are message edges.
  replayed  the same draws (randperm for the message half, randint for the negatives) repeated
            on CPU with the run's seed, for its epochs_run x steps_per_epoch steps. The runs drew
            on the GPU, whose random stream differs, so this matches them in distribution only.

    python scripts/negative_noise.py --config synapse_gnn/config_cv_cap150.json --fold F --out DIR
"""
import argparse
import json
import os

import torch

from synapse_gnn import cv
from synapse_gnn.data import spatial_split
from synapse_gnn.data.spatial_split import pair_keys
from synapse_gnn.utils import seed_everything


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    config = json.load(open(args.config))
    out = os.path.join(args.out, f"fold{args.fold}.json")
    assert not os.path.exists(out), f"{out} exists; results are never overwritten"
    os.makedirs(args.out, exist_ok=True)

    train = spatial_split.load_splits(cv.fold_config(config, args.fold))["train"]
    n, pos, cands = train.x.size(0), train.edge_label_index, train.edge_index
    pos_keys = pair_keys(pos, n)
    order = torch.argsort(pos_keys)
    cand_keys = pair_keys(cands, n)
    i = torch.searchsorted(pos_keys[order], cand_keys).clamp(max=pos_keys.numel() - 1)
    is_synapse = pos_keys[order][i] == cand_keys
    synapse_index = torch.where(is_synapse, order[i], -1)  # which synapse each candidate edge is
    P, C, half = pos.size(1), cands.size(1), pos.size(1) // 2
    known_share = is_synapse.float().mean().item()

    cfg = config["training"]
    results = {"fold": args.fold, "commit": cv.git_state(), "train_synapses": P, "train_candidate_edges": C, "runs": {}}
    for seed in config["cv"]["seeds"]:
        for variant in ("dense", "no_messages"):
            summary_path = os.path.join(config["cv"]["out_dir"], f"fold{args.fold}", f"seed{seed}", variant,
                                        "training_summary.json")
            steps = json.load(open(summary_path))["epochs_run"] * cfg["steps_per_epoch"]
            seed_everything(seed)
            known = message = drawn = 0
            for _ in range(steps):
                perm = torch.randperm(P)
                k = min(half, cfg["targets_per_step"])
                neg = torch.randint(C, (k,))
                hit = is_synapse[neg]
                known += int(hit.sum())
                if variant == "dense":
                    in_messages = torch.zeros(P, dtype=torch.bool)
                    in_messages[perm[half:]] = True
                    message += int(in_messages[synapse_index[neg][hit]].sum())
                drawn += k
            message_fraction = (P - half) / P if variant == "dense" else 0.0
            results["runs"][f"seed{seed}/{variant}"] = {
                "steps": steps, "drawn": drawn,
                "expected_known_synapse_share": known_share,
                "expected_message_edge_share": known_share * message_fraction,
                "replayed_known_synapse_share": known / drawn,
                "replayed_message_edge_share": message / drawn}
    with open(out, "x") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
