from __future__ import annotations

import torch
import torch.nn.functional as F


def accuracy(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    preds = logits[mask].argmax(dim=1)
    correct = (preds == labels[mask]).sum().item()
    total = int(mask.sum())
    return correct / total if total else 0.0


def masked_loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits[mask], labels[mask])


@torch.no_grad()
def evaluate(model, data) -> dict[str, float]:
    model.eval()
    logits = model(data.x, data.edge_index)
    return {
        "train_acc": accuracy(logits, data.y, data.train_mask),
        "val_acc": accuracy(logits, data.y, data.val_mask),
        "test_acc": accuracy(logits, data.y, data.test_mask),
        "val_loss": float(masked_loss(logits, data.y, data.val_mask).item()),
        "test_loss": float(masked_loss(logits, data.y, data.test_mask).item()),
    }
