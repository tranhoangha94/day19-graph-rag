"""Tùy chọn B: Đẩy đồ thị lên Neo4j."""
from __future__ import annotations

from typing import Any

from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER


class Neo4jGraphStore:
    """Lưu và truy vấn Knowledge Graph trên Neo4j."""

    def __init__(
        self,
        uri: str = NEO4J_URI,
        user: str = NEO4J_USER,
        password: str = NEO4J_PASSWORD,
    ) -> None:
        if not password:
            raise ValueError(
                "Thiếu NEO4J_PASSWORD. Cấu hình trong .env hoặc dùng --backend networkx."
            )
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def clear(self) -> None:
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def import_triples(self, triples: list[dict[str, Any]]) -> None:
        """Import triples vào Neo4j."""
        with self.driver.session() as session:
            for t in triples:
                session.run(
                    """
                    MERGE (s:Entity {name: $subject})
                    MERGE (o:Entity {name: $object})
                    MERGE (s)-[r:RELATION {type: $predicate}]->(o)
                    SET r.source_doc = $source_doc
                    """,
                    subject=t["subject"],
                    object=t["object"],
                    predicate=t["predicate"],
                    source_doc=t.get("source_doc", ""),
                )

    def get_neighbors_within_hops(self, entity: str, hops: int = 2) -> list[dict]:
        """Truy vấn Cypher lấy quan hệ trong N-hop."""
        query = f"""
        MATCH (start:Entity)
        WHERE toLower(start.name) CONTAINS toLower($entity)
        WITH start LIMIT 1
        MATCH path = (start)-[*1..{hops}]-(neighbor)
        UNWIND relationships(path) AS rel
        RETURN DISTINCT start.name AS subject,
               type(rel) AS predicate,
               endNode(rel).name AS object
        """
        with self.driver.session() as session:
            result = session.run(query, entity=entity)
            return [dict(record) for record in result]

    def textualize(self, records: list[dict]) -> str:
        if not records:
            return ""
        lines = [
            f"- {r['subject']} --[{r.get('predicate', 'RELATED_TO')}]--> {r['object']}"
            for r in records
        ]
        return "Thông tin từ Neo4j Knowledge Graph:\n" + "\n".join(lines)
