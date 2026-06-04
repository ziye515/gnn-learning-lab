from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        x = F.relu(self.lin1(x))
        return x


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv1(x, edge_index))


class GraphSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv1(x, edge_index))


class GAT(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float,
        heads: int = 8,
        output_heads: int = 1,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        per_head_hidden = max(1, hidden_dim // heads)
        self.conv1 = GATConv(in_dim, per_head_hidden, heads=heads, dropout=dropout)
        self.conv2 = GATConv(
            per_head_hidden * heads,
            out_dim,
            heads=output_heads,
            concat=False,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.elu(self.conv1(x, edge_index))


def build_model(
    name: str,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    dropout: float,
    gat_heads: int = 8,
    gat_output_heads: int = 1,
) -> nn.Module:
    name = name.lower()
    if name == "mlp":
        return MLP(in_dim, hidden_dim, out_dim, dropout)
    if name == "gcn":
        return GCN(in_dim, hidden_dim, out_dim, dropout)
    if name in {"sage", "graphsage"}:
        return GraphSAGE(in_dim, hidden_dim, out_dim, dropout)
    if name == "gat":
        return GAT(in_dim, hidden_dim, out_dim, dropout, gat_heads, gat_output_heads)
    raise ValueError(f"Unknown model: {name}. Choose from mlp, gcn, sage, gat.")
