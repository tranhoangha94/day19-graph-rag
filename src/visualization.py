"""Visualization Knowledge Graph."""
from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx

from src.graph_builder import KnowledgeGraphBuilder


def visualize_graph(
    builder: KnowledgeGraphBuilder,
    output_path,
    max_nodes: int = 60,
    figsize: tuple[int, int] = (16, 12),
) -> None:
    """Vẽ đồ thị và lưu PNG (dùng cho deliverable screenshot)."""
    graph = builder.graph
    if graph.number_of_nodes() == 0:
        raise ValueError("Đồ thị rỗng, không thể visualize.")

    # Lấy subgraph nếu quá lớn
    if graph.number_of_nodes() > max_nodes:
        degrees = dict(graph.degree())
        top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:max_nodes]
        graph = graph.subgraph(top_nodes).copy()

    plt.figure(figsize=figsize)
    pos = nx.spring_layout(graph, seed=42, k=1.5)

    nx.draw_networkx_nodes(
        graph, pos, node_size=400, node_color="#4A90D9", alpha=0.85
    )
    nx.draw_networkx_labels(graph, pos, font_size=7, font_weight="bold")
    nx.draw_networkx_edges(
        graph, pos, edge_color="#888888", arrows=True, arrowsize=12, alpha=0.6
    )

    edge_labels = {}
    for u, v, data in graph.edges(data=True):
        preds = data.get("predicates", ["REL"])
        edge_labels[(u, v)] = preds[0][:12]

    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=6)

    plt.title("Knowledge Graph - Tech/EV Company Corpus", fontsize=14)
    plt.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
