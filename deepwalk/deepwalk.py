from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DeepWalk embeddings with PyTorch.")
    parser.add_argument("--dataset", choices=["karate", "triples", "edge-list"], default="karate")
    parser.add_argument("--input", default=None)
    parser.add_argument("--source-col", default="head")
    parser.add_argument("--target-col", default="tail")
    parser.add_argument("--max-edges", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--num-walks", type=int, default=10)
    parser.add_argument("--walk-length", type=int, default=40)
    parser.add_argument("--window-size", type=int, default=3)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--negative-samples", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_graph(args: argparse.Namespace) -> nx.Graph:
    if args.dataset == "karate":
        graph = nx.karate_club_graph()
        graph = nx.relabel_nodes(graph, {node: str(node) for node in graph.nodes})
        for node, data in graph.nodes(data=True):
            data["label"] = data.get("club", "unknown")
        return graph

    if not args.input:
        raise ValueError("--input is required when dataset is triples or edge-list.")

    data = pd.read_csv(args.input)
    if args.max_edges:
        data = data.head(args.max_edges)

    graph = nx.Graph()
    for _, row in data.iterrows():
        graph.add_edge(str(row[args.source_col]), str(row[args.target_col]))

    if args.max_nodes and graph.number_of_nodes() > args.max_nodes:
        selected = [node for node, _ in sorted(graph.degree, key=lambda item: item[1], reverse=True)[: args.max_nodes]]
        graph = graph.subgraph(selected).copy()

    return graph


def random_walk(graph: nx.Graph, start: str, walk_length: int) -> list[str]:
    walk = [start]
    current = start
    for _ in range(walk_length - 1):
        neighbors = list(graph.neighbors(current))
        if not neighbors:
            break
        current = random.choice(neighbors)
        walk.append(current)
    return walk


def generate_walks(graph: nx.Graph, num_walks: int, walk_length: int, seed: int) -> list[list[str]]:
    random.seed(seed)
    nodes = list(graph.nodes)
    walks = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walks.append(random_walk(graph, node, walk_length))
    return walks


def build_vocab(walks: list[list[str]]) -> tuple[dict[str, int], list[str], np.ndarray]:
    counter = Counter()
    for walk in walks:
        counter.update(walk)

    nodes = sorted(counter.keys())
    node_to_id = {node: idx for idx, node in enumerate(nodes)}
    counts = np.array([counter[node] for node in nodes], dtype=np.float64)
    negative_probs = counts**0.75
    negative_probs = negative_probs / negative_probs.sum()
    return node_to_id, nodes, negative_probs


def build_skipgram_pairs(
    walks: list[list[str]],
    node_to_id: dict[str, int],
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    centers: list[int] = []
    contexts: list[int] = []

    for walk in walks:
        ids = [node_to_id[node] for node in walk]
        for i, center in enumerate(ids):
            left = max(0, i - window_size)
            right = min(len(ids), i + window_size + 1)
            for j in range(left, right):
                if i == j:
                    continue
                centers.append(center)
                contexts.append(ids[j])

    return torch.tensor(centers, dtype=torch.long), torch.tensor(contexts, dtype=torch.long)


class SkipGramNegativeSampling(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.center_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.center_embeddings.weight)
        nn.init.xavier_uniform_(self.context_embeddings.weight)

    def forward(
        self,
        centers: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        center_vec = self.center_embeddings(centers)
        positive_vec = self.context_embeddings(positives)
        negative_vec = self.context_embeddings(negatives)

        positive_score = torch.sum(center_vec * positive_vec, dim=1)
        positive_loss = F.logsigmoid(positive_score)

        negative_score = torch.bmm(negative_vec, center_vec.unsqueeze(2)).squeeze(2)
        negative_loss = F.logsigmoid(-negative_score).sum(dim=1)

        return -(positive_loss + negative_loss).mean()


def train_deepwalk(
    centers: torch.Tensor,
    contexts: torch.Tensor,
    negative_probs: np.ndarray,
    embedding_dim: int,
    negative_samples: int,
    epochs: int,
    batch_size: int,
    lr: float,
) -> SkipGramNegativeSampling:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SkipGramNegativeSampling(len(negative_probs), embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataset = TensorDataset(centers, contexts)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    probs = torch.tensor(negative_probs, dtype=torch.float32, device=device)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch_centers, batch_contexts in tqdm(loader, leave=False):
            batch_centers = batch_centers.to(device)
            batch_contexts = batch_contexts.to(device)
            negatives = torch.multinomial(
                probs,
                num_samples=batch_centers.size(0) * negative_samples,
                replacement=True,
            ).view(batch_centers.size(0), negative_samples)

            loss = model(batch_centers, batch_contexts, negatives)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_centers.size(0)
            total_samples += batch_centers.size(0)

        print(f"Epoch {epoch:03d} | loss={total_loss / total_samples:.4f}")

    return model.cpu()


def save_walks(walks: list[list[str]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for walk in walks:
            f.write(" ".join(walk) + "\n")


def save_embeddings(model: SkipGramNegativeSampling, nodes: list[str], output_path: Path) -> pd.DataFrame:
    embeddings = model.center_embeddings.weight.detach().numpy()
    columns = [f"dim_{idx}" for idx in range(embeddings.shape[1])]
    table = pd.DataFrame(embeddings, columns=columns)
    table.insert(0, "node", nodes)
    table.to_csv(output_path, index=False, encoding="utf-8-sig")
    return table


def save_pca_plot(graph: nx.Graph, embeddings: pd.DataFrame, output_dir: Path) -> None:
    matrix = embeddings.drop(columns=["node"]).to_numpy()
    coords = PCA(n_components=2, random_state=42).fit_transform(matrix)
    table = pd.DataFrame({"node": embeddings["node"], "x": coords[:, 0], "y": coords[:, 1]})
    table.to_csv(output_dir / "embedding_2d.csv", index=False, encoding="utf-8-sig")

    labels = [graph.nodes[node].get("label", "node") for node in table["node"]]
    unique_labels = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    colors = [unique_labels[label] for label in labels]

    plt.figure(figsize=(8, 6))
    plt.scatter(table["x"], table["y"], c=colors, cmap="tab10", s=60, alpha=0.85)
    for _, row in table.head(40).iterrows():
        plt.text(row["x"], row["y"], str(row["node"]), fontsize=8)
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("DeepWalk Embeddings")
    plt.tight_layout()
    plt.savefig(output_dir / "embedding_pca.png", dpi=160)
    plt.close()


def nearest_neighbors(embeddings: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    nodes = embeddings["node"].tolist()
    matrix = embeddings.drop(columns=["node"]).to_numpy(dtype=np.float64)
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    similarity = matrix @ matrix.T

    rows = []
    for i, node in enumerate(nodes):
        order = np.argsort(-similarity[i])
        neighbors = [idx for idx in order if idx != i][:top_k]
        for rank, j in enumerate(neighbors, start=1):
            rows.append(
                {
                    "node": node,
                    "rank": rank,
                    "neighbor": nodes[j],
                    "cosine_similarity": similarity[i, j],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = load_graph(args)
    print(f"Loaded graph: nodes={graph.number_of_nodes()}, edges={graph.number_of_edges()}")

    walks = generate_walks(graph, args.num_walks, args.walk_length, args.seed)
    save_walks(walks, output_dir / "walks.txt")

    node_to_id, nodes, negative_probs = build_vocab(walks)
    centers, contexts = build_skipgram_pairs(walks, node_to_id, args.window_size)
    print(f"Training pairs: {len(centers)}")

    model = train_deepwalk(
        centers=centers,
        contexts=contexts,
        negative_probs=negative_probs,
        embedding_dim=args.embedding_dim,
        negative_samples=args.negative_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    embeddings = save_embeddings(model, nodes, output_dir / "embeddings.csv")
    save_pca_plot(graph, embeddings, output_dir)
    neighbors = nearest_neighbors(embeddings)
    neighbors.to_csv(output_dir / "nearest_neighbors.csv", index=False, encoding="utf-8-sig")

    print("\nNearest neighbors:")
    print(neighbors.head(15).to_string(index=False))
    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
