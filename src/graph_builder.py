"""Bước 2: Xây dựng đồ thị Knowledge Graph."""
from __future__ import annotations

from typing import Any

import networkx as nx

from src.utils import normalize_entity


class KnowledgeGraphBuilder:
    """Xây dựng đồ thị có hướng từ danh sách triples (NetworkX)."""

    def __init__(self) -> None:
        self.graph = nx.DiGraph()

    def add_triples(self, triples: list[dict[str, Any]]) -> None:
        """Thêm triples vào đồ thị với khử trùng lặp node."""
        for triple in triples:
            subj = normalize_entity(str(triple["subject"]))
            obj = normalize_entity(str(triple["object"]))
            pred = str(triple["predicate"]).upper().replace(" ", "_")
            source_doc = triple.get("source_doc", "")

            if not subj or not obj or not pred:
                continue

            self._ensure_node(subj)
            self._ensure_node(obj)

            if self.graph.has_edge(subj, obj):
                existing = self.graph[subj][obj]
                if pred not in existing.get("predicates", []):
                    existing["predicates"].append(pred)
                if source_doc and source_doc not in existing.get("sources", []):
                    existing["sources"].append(source_doc)
            else:
                self.graph.add_edge(
                    subj,
                    obj,
                    predicates=[pred],
                    sources=[source_doc] if source_doc else [],
                )

    def _ensure_node(self, name: str) -> None:
        if not self.graph.has_node(name):
            self.graph.add_node(name, label=name)

    def merge_duplicate_nodes(self, aliases: dict[str, str] | None = None) -> None:
        """Gộp các node trùng nghĩa (deduplication nâng cao)."""
        aliases = aliases or {}
        for alias, canonical in aliases.items():
            if self.graph.has_node(alias) and alias != canonical:
                nx.relabel_nodes(self.graph, {alias: canonical}, copy=False)

    def get_stats(self) -> dict[str, int]:
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
        }

    def save(self, path) -> None:
        import pickle

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.graph, f)

    def load(self, path) -> nx.DiGraph:
        import pickle

        with open(path, "rb") as f:
            self.graph = pickle.load(f)
        return self.graph

    def find_node(self, entity: str) -> str | None:
        """Tìm node khớp tên thực thể (không phân biệt hoa thường)."""
        entity_lower = entity.lower()
        for node in self.graph.nodes:
            if node.lower() == entity_lower:
                return node
        # Partial match
        for node in self.graph.nodes:
            if entity_lower in node.lower() or node.lower() in entity_lower:
                return node
        return None

    def get_subgraph_within_hops(self, start_node: str, hops: int = 2) -> nx.DiGraph:
        """BFS lấy subgraph trong phạm vi N-hop."""
        if start_node not in self.graph:
            return nx.DiGraph()

        visited = {start_node}
        frontier = {start_node}
        for _ in range(hops):
            next_frontier: set[str] = set()
            for node in frontier:
                neighbors = set(self.graph.successors(node)) | set(
                    self.graph.predecessors(node)
                )
                for nb in neighbors:
                    if nb not in visited:
                        visited.add(nb)
                        next_frontier.add(nb)
            frontier = next_frontier

        return self.graph.subgraph(visited).copy()

    def textualize_subgraph(self, subgraph: nx.DiGraph) -> str:
        """Chuyển subgraph thành văn bản cho LLM."""
        if subgraph.number_of_edges() == 0:
            nodes = ", ".join(subgraph.nodes)
            return f"Các thực thể liên quan: {nodes}" if nodes else ""

        lines: list[str] = []
        for u, v, data in subgraph.edges(data=True):
            preds = ", ".join(data.get("predicates", ["RELATED_TO"]))
            lines.append(f"- {u} --[{preds}]--> {v}")
        return "Thông tin từ Knowledge Graph:\n" + "\n".join(lines)
