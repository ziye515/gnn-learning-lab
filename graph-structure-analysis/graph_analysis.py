from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze basic graph structure.")
    parser.add_argument("--dataset", choices=["karate", "triples", "edge-list"], default="karate")
    parser.add_argument("--input", default=None, help="CSV edge list or triples file.")
    parser.add_argument("--source-col", default="head")
    parser.add_argument("--target-col", default="tail")
    parser.add_argument("--relation-col", default="relation_label")
    parser.add_argument("--max-edges", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--layout-nodes", type=int, default=300)
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


def load_graph(args: argparse.Namespace) -> nx.Graph:
    if args.dataset == "karate":
        graph = nx.karate_club_graph()
        return nx.relabel_nodes(graph, {node: str(node) for node in graph.nodes})

    if not args.input:
        raise ValueError("--input is required when dataset is triples or edge-list.")

    path = Path(args.input)
    data = pd.read_csv(path)
    if args.max_edges:
        data = data.head(args.max_edges)

    graph = nx.Graph()
    for _, row in data.iterrows():
        source = str(row[args.source_col])
        target = str(row[args.target_col])
        attrs = {}
        if args.relation_col in row:
            attrs["relation"] = str(row[args.relation_col])
        graph.add_edge(source, target, **attrs)
    return graph


def graph_summary(graph: nx.Graph) -> pd.DataFrame:
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    components = list(nx.connected_components(graph))
    largest_cc = graph.subgraph(max(components, key=len)).copy() if components else graph.copy()
    degrees = dict(graph.degree())

    if largest_cc.number_of_nodes() > 1:
        diameter = nx.diameter(largest_cc)
        avg_shortest_path = nx.average_shortest_path_length(largest_cc)
    else:
        diameter = 0
        avg_shortest_path = 0.0

    row = {
        "nodes": node_count,
        "edges": edge_count,
        "density": nx.density(graph),
        "connected_components": len(components),
        "largest_component_nodes": largest_cc.number_of_nodes(),
        "average_degree": sum(degrees.values()) / node_count if node_count else 0.0,
        "average_clustering": nx.average_clustering(graph) if node_count else 0.0,
        "transitivity": nx.transitivity(graph),
        "largest_component_diameter": diameter,
        "largest_component_avg_shortest_path": avg_shortest_path,
    }
    return pd.DataFrame([row])


def centrality_table(graph: nx.Graph, top_k: int) -> pd.DataFrame:
    degree = nx.degree_centrality(graph)
    betweenness = nx.betweenness_centrality(graph)
    closeness = nx.closeness_centrality(graph)
    pagerank = nx.pagerank(graph)

    try:
        eigenvector = nx.eigenvector_centrality(graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eigenvector = {node: 0.0 for node in graph.nodes}

    rows = []
    for node in graph.nodes:
        rows.append(
            {
                "node": node,
                "degree": graph.degree(node),
                "degree_centrality": degree[node],
                "betweenness": betweenness[node],
                "closeness": closeness[node],
                "eigenvector": eigenvector[node],
                "pagerank": pagerank[node],
            }
        )

    table = pd.DataFrame(rows)
    return table.sort_values(["pagerank", "degree"], ascending=False).head(top_k)


def community_table(graph: nx.Graph) -> pd.DataFrame:
    communities = list(nx.algorithms.community.greedy_modularity_communities(graph))
    rows = []
    for idx, community in enumerate(communities):
        for node in sorted(community):
            rows.append({"community": idx, "node": node, "community_size": len(community)})
    return pd.DataFrame(rows)


def plot_degree_distribution(graph: nx.Graph, output_path: Path) -> None:
    degrees = [degree for _, degree in graph.degree()]
    plt.figure(figsize=(7, 4))
    plt.hist(degrees, bins=30, color="#3B82F6", edgecolor="white")
    plt.xlabel("Degree")
    plt.ylabel("Node Count")
    plt.title("Degree Distribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_network_overview(graph: nx.Graph, output_path: Path, layout_nodes: int) -> None:
    if graph.number_of_nodes() > layout_nodes:
        degree_sorted = sorted(graph.degree, key=lambda item: item[1], reverse=True)
        selected = [node for node, _ in degree_sorted[:layout_nodes]]
        graph = graph.subgraph(selected).copy()

    pos = nx.spring_layout(graph, seed=42)
    degrees = dict(graph.degree())
    node_sizes = [80 + degrees[node] * 20 for node in graph.nodes]

    plt.figure(figsize=(9, 7))
    nx.draw_networkx_edges(graph, pos, alpha=0.25, width=0.8)
    nx.draw_networkx_nodes(
        graph,
        pos,
        node_size=node_sizes,
        node_color=list(degrees.values()),
        cmap="viridis",
        alpha=0.9,
    )
    labels = {node: node for node, degree in degrees.items() if degree >= sorted(degrees.values())[-min(10, len(degrees))]}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8)
    plt.title("Network Overview")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = load_graph(args)
    print(f"Loaded graph: nodes={graph.number_of_nodes()}, edges={graph.number_of_edges()}")

    summary = graph_summary(graph)
    centrality = centrality_table(graph, args.top_k)
    communities = community_table(graph)

    summary.to_csv(output_dir / "graph_summary.csv", index=False, encoding="utf-8-sig")
    centrality.to_csv(output_dir / "centrality.csv", index=False, encoding="utf-8-sig")
    communities.to_csv(output_dir / "communities.csv", index=False, encoding="utf-8-sig")

    plot_degree_distribution(graph, output_dir / "degree_distribution.png")
    plot_network_overview(graph, output_dir / "network_overview.png", args.layout_nodes)

    print(summary.to_string(index=False))
    print("\nTop central nodes:")
    print(centrality[["node", "degree", "pagerank", "betweenness"]].to_string(index=False))
    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
