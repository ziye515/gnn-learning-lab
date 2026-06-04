from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures


def load_planetoid_dataset(name: str = "Cora", root: str = "../data/pyg"):
    dataset = Planetoid(root=str(Path(root)), name=name, transform=NormalizeFeatures())
    data = dataset[0]
    return dataset, data


def describe_dataset(dataset, data) -> dict[str, int]:
    return {
        "num_graphs": len(dataset),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.num_edges),
        "num_features": int(dataset.num_features),
        "num_classes": int(dataset.num_classes),
        "train_nodes": int(data.train_mask.sum()),
        "val_nodes": int(data.val_mask.sum()),
        "test_nodes": int(data.test_mask.sum()),
    }


def move_to_device(data, device: torch.device):
    return data.to(device)
