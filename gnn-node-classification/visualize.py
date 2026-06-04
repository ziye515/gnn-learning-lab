from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.decomposition import PCA

from dataset import load_planetoid_dataset, move_to_device
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize node embeddings.")
    parser.add_argument("--model", choices=["mlp", "gcn", "sage", "gat"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument("--data-root", default="../data/pyg")
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


@torch.no_grad()
def get_embeddings(model, data) -> torch.Tensor:
    model.eval()
    return model.encode(data.x, data.edge_index).cpu()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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

    embeddings = get_embeddings(model, data)
    coords = PCA(n_components=2, random_state=42).fit_transform(embeddings.numpy())
    labels = data.y.cpu().numpy()

    table = pd.DataFrame({"node_id": range(data.num_nodes), "x": coords[:, 0], "y": coords[:, 1], "label": labels})
    table.to_csv(output_dir / f"embedding_{args.model}.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(table["x"], table["y"], c=table["label"], cmap="tab10", s=12, alpha=0.85)
    plt.legend(*scatter.legend_elements(), title="Class", loc="best", fontsize=8)
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title(f"{args.model.upper()} Node Embeddings on Cora")
    plt.tight_layout()
    plt.savefig(output_dir / f"embedding_{args.model}.png", dpi=180)
    plt.close()

    print(f"Saved embedding visualization to: {(output_dir / f'embedding_{args.model}.png').resolve()}")


if __name__ == "__main__":
    main()
