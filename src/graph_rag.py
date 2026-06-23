"""Bước 3: GraphRAG Querying - BFS multi-hop + LLM."""
from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import GRAPH_HOP_DEPTH, OPENAI_API_KEY, OPENAI_MODEL
from src.graph_builder import KnowledgeGraphBuilder
from src.neo4j_builder import Neo4jGraphStore


ANSWER_SYSTEM_PROMPT = """Bạn là trợ lý trả lời câu hỏi dựa trên Knowledge Graph.
Chỉ dùng thông tin trong ngữ cảnh được cung cấp.
Nếu không đủ thông tin, nói rõ "Không đủ thông tin trong đồ thị".
Trả lời ngắn gọn, chính xác, bằng tiếng Việt hoặc tiếng Anh tùy ngôn ngữ câu hỏi."""


class GraphRAG:
    """GraphRAG: trích xuất entity → BFS 2-hop → textualize → LLM."""

    def __init__(
        self,
        graph: KnowledgeGraphBuilder | None = None,
        neo4j_store: Neo4jGraphStore | None = None,
        hop_depth: int = GRAPH_HOP_DEPTH,
    ) -> None:
        self.graph = graph
        self.neo4j = neo4j_store
        self.hop_depth = hop_depth
        self.llm = ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=0,
        )

    def extract_entity_from_question(self, question: str) -> str | None:
        """Trích xuất thực thể chính từ câu hỏi (rule-based + graph lookup)."""
        # Thử khớp trực tiếp với node trong graph
        if self.graph:
            words = re.findall(r"[A-Za-z][A-Za-z0-9&.\-']*", question)
            for length in range(min(4, len(words)), 0, -1):
                for i in range(len(words) - length + 1):
                    candidate = " ".join(words[i : i + length])
                    node = self.graph.find_node(candidate)
                    if node:
                        return node

        # Fallback: LLM trích xuất entity
        messages = [
            SystemMessage(
                content="Trích xuất MỘT thực thể chính (công ty/người/sản phẩm) từ câu hỏi. "
                "Trả về JSON: {\"entity\": \"...\"}"
            ),
            HumanMessage(content=question),
        ]
        response = self.llm.invoke(messages)
        try:
            content = response.content.strip()
            if "```" in content:
                content = content.split("```")[1].replace("json", "")
            data = json.loads(content)
            return data.get("entity")
        except (json.JSONDecodeError, AttributeError):
            return None

    def retrieve_context(self, question: str) -> tuple[str, str | None]:
        """Lấy ngữ cảnh từ đồ thị qua BFS."""
        entity = self.extract_entity_from_question(question)
        if not entity:
            return "Không tìm thấy thực thể trong câu hỏi.", None

        if self.neo4j:
            records = self.neo4j.get_neighbors_within_hops(entity, self.hop_depth)
            context = self.neo4j.textualize(records)
            return context, entity

        if self.graph:
            node = self.graph.find_node(entity) or entity
            subgraph = self.graph.get_subgraph_within_hops(node, self.hop_depth)
            context = self.graph.textualize_subgraph(subgraph)
            return context, node

        return "", entity

    def query(self, question: str) -> dict:
        """Pipeline GraphRAG đầy đủ."""
        context, entity = self.retrieve_context(question)
        messages = [
            SystemMessage(content=ANSWER_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Câu hỏi: {question}\n\nNgữ cảnh:\n{context}\n\nTrả lời:"
            ),
        ]
        response = self.llm.invoke(messages)
        return {
            "question": question,
            "entity": entity,
            "context": context,
            "answer": response.content,
            "method": "graphrag",
        }
