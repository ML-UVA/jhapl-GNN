import argparse
import json
import os
import random

import numpy as np
import torch

from config import INTERMEDIATE_DIR
from synapse_gnn.models.gnn import SynapsePredictor
from synapse_gnn.training.train_engine import checkpoint_path, run_training
from synapse_gnn.evaluation.all_candidates import run_full_evaluation
from synapse_gnn.evaluation.visualizations import generate_all_visualizations
from synapse_gnn.data import spatial_split


def parse_args():
    parser = argparse.ArgumentParser(description="Config-driven GraphConv synapse predictor pipeline")
    parser.add_argument('--config', type=str, default="synapse_gnn/config.json", help="Path to the JSON configuration file")
    parser.add_argument('--build_data', action='store_true', help="Run preprocessing, ground truth, graph building and the split before training")
    parser.add_argument('--split_only', action='store_true', help="Rebuild train/val/test from existing graph and label files, then exit")
    parser.add_argument('--eval_only', action='store_true', help="Evaluate the checkpoint already in model_out, without training")
    parser.add_argument('--skip_viz', action='store_true', help="Skip the visualization stage")
    return parser.parse_args()


def seed_everything(seed):
    """Same seed, same subgraph samples, same numbers: needed to compare runs fairly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_empty(folder):
    """Results are never overwritten: every run needs its own output folders."""
    if os.path.isdir(folder) and os.listdir(folder):
        raise FileExistsError(f"{folder} already has results. Point the config at a new folder.")
    os.makedirs(folder, exist_ok=True)


def main():
    args = parse_args()
    print(f"Loading configuration from: {args.config}")
    with open(args.config, 'r') as f:
        config = json.load(f)

    if config["architecture"]["use_edge_weights"] or config["graph_generation"]["load_edge_weights"]:
        raise NotImplementedError("all_candidates.py does not score edge weights yet; use the Euclidean graph.")

    seed_everything(config["seed"])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using compute device: {device}")

    # --- STAGE 0: DATA GENERATION ---
    if args.build_data:
        spatial_split.refuse_overwrite(config["paths"]["split_dir"])  # fail before the slow part
        sources = [os.path.join(config["paths"]["data_dir"], "x_features.pt"), str(INTERMEDIATE_DIR / "synapses.pt")]
        for path in sources:
            if os.path.exists(path):
                raise FileExistsError(f"--build_data would overwrite {path}. Use --split_only to reuse it.")
        # Imported here so --split_only and training runs don't need the preprocessing dependencies.
        from synapse_gnn.data_prep import preprocessing, build_demo_euc_graph
        from data_prep import build_synapses

        print("\n" + "=" * 50)
        print(" STAGE 0: BUILDING DATASET FROM SCRATCH")
        print("=" * 50)
        preprocessing.main(config_path=args.config)
        build_synapses.main(config_path=args.config)
        build_demo_euc_graph.main(config_path=args.config)

    if args.build_data or args.split_only:
        spatial_split.generate_spatial_masks_and_stitch(config)
        if args.split_only:
            return
        print("\n--- Data Generation Complete! Transitioning to ML Pipeline ---\n")

    # --- STAGE 1: ML PIPELINE ---
    require_empty(config["paths"]["visualization_output"])
    if not args.eval_only:
        require_empty(config["paths"]["model_out"])

    # 1. LOAD THE SPLITS (built by --split_only or --build_data)
    splits = spatial_split.load_splits(config)

    use_weights = config["architecture"].get("use_edge_weights", True)
    print(f"Using edge weights: {use_weights}")

    # 2. INITIALIZE MODEL
    num_features = len(config["architecture"].get("selected_features", [0, 1, 2, 3, 4, 5, 6, 7]))
    model = SynapsePredictor(
        in_channels=num_features,
        hidden_channels=config["architecture"]["hidden_dim"],
        use_edge_weights=use_weights
    ).to(device)

    # 3. TRAIN: run_training picks the best checkpoint and early-stops on its second
    #    argument, so it gets VAL. Test is never seen until step 4.
    if args.eval_only:
        best_model_path = checkpoint_path(splits["train"], config)
    else:
        best_model_path = run_training(model, splits["train"], splits["val"], config, device)

    # 4. EVALUATE: the only step that scores test. Reseeded so --eval_only gives the same numbers.
    seed_everything(config["seed"])
    run_full_evaluation(model, best_model_path, splits, config, device)

    # 5. VISUALIZE
    if not args.skip_viz:
        generate_all_visualizations(model, splits["train"], splits["test"], config, device)


if __name__ == "__main__":
    main()
