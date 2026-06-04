from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dataset import describe_dataset, load_planetoid_dataset, move_to_device
from metrics import evaluate
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained GNN model.")
    parser.add_argument("--model", choices=["mlp", "gcn", "sage", "gat"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--data-root", default="../data/pyg")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset, data = load_planetoid_dataset(args.dataset, args.data_root)
    data = move_to_device(data, device)
    checkpoint = torch.load(Path(args.checkpoint), map_location=device)

    model = build_model(
        name=args.model,
        in_dim=dataset.num_features,
        hidden_dim=checkpoint["hidden_dim"],
        out_dim=dataset.num_classes,
        dropout=checkpoint["dropout"],
        gat_heads=checkpoint.get("gat_heads", 8),
        gat_output_heads=checkpoint.get("gat_output_heads", 1),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    scores = evaluate(model, data)

    print("Dataset summary:")
    print(describe_dataset(dataset, data))
    print(f"Using device: {device}")
    print(f"Train accuracy: {scores['train_acc']:.4f}")
    print(f"Val accuracy:   {scores['val_acc']:.4f}")
    print(f"Test accuracy:  {scores['test_acc']:.4f}")


if __name__ == "__main__":
    main()
