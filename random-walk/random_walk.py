from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate random walks on a graph.")
    parser.add_argument("--dataset", choices=["karate", "triples", "edge-list"], default="karate")
    parser.add_argument("--input", default=None)
    parser.add_argument("--source-col", default="head")
    parser.add_argument("--target-col", default="tail")
    parser.add_argument("--max-edges", type=int, default=None)
    parser.add_argument("--num-walks", type=int, default=10)
    parser.add_argument("--walk-length", type=int, default=20)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--q", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


def load_graph(args: argparse.Namespace) -> nx.Graph:
    if args.dataset == "karate":
        graph = nx.karate_club_graph()
        return nx.relabel_nodes(graph, {node: str(node) for node in graph.nodes})

    if not args.input:
        raise ValueError("--input is required when dataset is triples or edge-list.")

    data = pd.read_csv(args.input)
    if args.max_edges:
        data = data.head(args.max_edges)

    graph = nx.Graph()
    for _, row in data.iterrows():
        graph.add_edge(str(row[args.source_col]), str(row[args.target_col]))
    return graph


def choose_next_node(graph: nx.Graph, previous: str | None, current: str, p: float, q: float) -> str | None:
    neighbors = list(graph.neighbors(current))
    if not neighbors:
        return None

    if previous is None:
        return random.choice(neighbors)

    weights = []
    for neighbor in neighbors:
        if neighbor == previous:
            weights.append(1.0 / p)
        elif graph.has_edge(previous, neighbor):
            weights.append(1.0)
        else:
            weights.append(1.0 / q)

    total = sum(weights)
    probs = [weight / total for weight in weights]
    return random.choices(neighbors, weights=probs, k=1)[0]


def random_walk(graph: nx.Graph, start: str, walk_length: int, p: float = 1.0, q: float = 1.0) -> list[str]:
    walk = [start]
    previous = None
    current = start

    for _ in range(walk_length - 1):
        next_node = choose_next_node(graph, previous, current, p, q)
        if next_node is None:
            break
        walk.append(next_node)
        previous, current = current, next_node

    return walk


def generate_walks(
    graph: nx.Graph,
    num_walks: int,
    walk_length: int,
    p: float,
    q: float,
    seed: int,
) -> list[list[str]]:
    random.seed(seed)
    nodes = list(graph.nodes)
    walks = []

    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walks.append(random_walk(graph, node, walk_length, p, q))

    return walks


def save_walks(walks: list[list[str]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for walk in walks:
            f.write(" ".join(walk) + "\n")


def visit_frequency(walks: list[list[str]]) -> pd.DataFrame:
    counter = Counter()
    for walk in walks:
        counter.update(walk)

    rows = [{"node": node, "visits": visits} for node, visits in counter.items()]
    table = pd.DataFrame(rows)
    return table.sort_values("visits", ascending=False)


def plot_visit_frequency(table: pd.DataFrame, output_path: Path, top_k: int = 20) -> None:
    top = table.head(top_k).iloc[::-1]
    plt.figure(figsize=(8, 5))
    plt.barh(top["node"].astype(str), top["visits"], color="#10B981")
    plt.xlabel("Visit Count")
    plt.ylabel("Node")
    plt.title("Top Visited Nodes in Random Walks")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = load_graph(args)
    print(f"Loaded graph: nodes={graph.number_of_nodes()}, edges={graph.number_of_edges()}")

    walks = generate_walks(
        graph=graph,
        num_walks=args.num_walks,
        walk_length=args.walk_length,
        p=args.p,
        q=args.q,
        seed=args.seed,
    )
    freq = visit_frequency(walks)

    save_walks(walks, output_dir / "walks.txt")
    freq.to_csv(output_dir / "visit_frequency.csv", index=False, encoding="utf-8-sig")
    plot_visit_frequency(freq, output_dir / "visit_frequency.png")

    print(f"Generated walks: {len(walks)}")
    print("Example walk:")
    print(" -> ".join(walks[0]))
    print("\nTop visited nodes:")
    print(freq.head(10).to_string(index=False))
    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
