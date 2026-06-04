from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from dataset import describe_dataset, load_planetoid_dataset, move_to_device
from metrics import accuracy, evaluate, masked_loss
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MLP/GCN/GraphSAGE/GAT on Cora.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", choices=["mlp", "gcn", "sage", "gat"], default="gcn")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_args(args: argparse.Namespace, config: dict) -> argparse.Namespace:
    dataset_cfg = config.get("dataset", {})
    train_cfg = config.get("training", {})

    args.dataset = args.dataset or dataset_cfg.get("name", "Cora")
    args.data_root = args.data_root or dataset_cfg.get("root", "../data/pyg")
    args.epochs = args.epochs or train_cfg.get("epochs", 200)
    args.lr = args.lr or train_cfg.get("lr", 0.01)
    args.weight_decay = args.weight_decay if args.weight_decay is not None else train_cfg.get("weight_decay", 5e-4)
    args.hidden_dim = args.hidden_dim or train_cfg.get("hidden_dim", 64)
    args.dropout = args.dropout if args.dropout is not None else train_cfg.get("dropout", 0.5)
    args.patience = args.patience or train_cfg.get("patience", 50)
    args.seed = args.seed or train_cfg.get("seed", 42)
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, data, optimizer) -> tuple[float, float]:
    model.train()
    optimizer.zero_grad()
    logits = model(data.x, data.edge_index)
    loss = masked_loss(logits, data.y, data.train_mask)
    loss.backward()
    optimizer.step()
    train_acc = accuracy(logits, data.y, data.train_mask)
    return float(loss.item()), train_acc


def save_history(history: list[dict[str, float]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def plot_history(history: list[dict[str, float]], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, [row["train_loss"] for row in history], label="train")
    plt.plot(epochs, [row["val_loss"] for row in history], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, [row["train_acc"] for row in history], label="train")
    plt.plot(epochs, [row["val_acc"] for row in history], label="val")
    plt.plot(epochs, [row["test_acc"] for row in history], label="test")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def update_summary(path: Path, row: dict[str, float | str | int]) -> None:
    if path.exists():
        summary = pd.read_csv(path)
        summary = summary[summary["model"] != row["model"]]
        summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
    else:
        summary = pd.DataFrame([row])
    summary = summary.sort_values("model")
    summary.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    args = resolve_args(args, config)
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset, data = load_planetoid_dataset(args.dataset, args.data_root)
    data = move_to_device(data, device)

    print("Dataset summary:")
    print(describe_dataset(dataset, data))
    print(f"Using device: {device}")

    gat_cfg = config.get("models", {}).get("gat", {})
    model = build_model(
        name=args.model,
        in_dim=dataset.num_features,
        hidden_dim=args.hidden_dim,
        out_dim=dataset.num_classes,
        dropout=args.dropout,
        gat_heads=gat_cfg.get("heads", 8),
        gat_output_heads=gat_cfg.get("output_heads", 1),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = -1.0
    best_test_acc = 0.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []
    checkpoint_path = checkpoint_dir / f"best_{args.model}.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, data, optimizer)
        scores = evaluate(model, data)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": scores["val_loss"],
            "test_loss": scores["test_loss"],
            "train_acc": train_acc,
            "val_acc": scores["val_acc"],
            "test_acc": scores["test_acc"],
        }
        history.append(row)

        if scores["val_acc"] > best_val_acc:
            best_val_acc = scores["val_acc"]
            best_test_acc = scores["test_acc"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model": args.model,
                    "model_state_dict": model.state_dict(),
                    "dataset": args.dataset,
                    "num_features": dataset.num_features,
                    "num_classes": dataset.num_classes,
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "gat_heads": gat_cfg.get("heads", 8),
                    "gat_output_heads": gat_cfg.get("output_heads", 1),
                    "best_val_acc": best_val_acc,
                    "best_test_acc": best_test_acc,
                    "best_epoch": best_epoch,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"loss={train_loss:.4f} train={train_acc:.4f} "
                f"val={scores['val_acc']:.4f} test={scores['test_acc']:.4f}"
            )

        if stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    save_history(history, output_dir / f"history_{args.model}.csv")
    plot_history(history, output_dir / f"curve_{args.model}.png")

    summary_row = {
        "model": args.model,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc_at_best_val": best_test_acc,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }
    update_summary(output_dir / "summary.csv", summary_row)

    print(
        f"Best epoch={best_epoch}, "
        f"best_val_acc={best_val_acc:.4f}, "
        f"test_acc_at_best_val={best_test_acc:.4f}"
    )
    print(f"Saved checkpoint to: {checkpoint_path.resolve()}")


if __name__ == "__main__":
    main()
