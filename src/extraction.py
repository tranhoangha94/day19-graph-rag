"""Bước 1: Trích xuất thực thể và quan hệ (Indexing) bằng LLM."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import OPENAI_API_KEY, OPENAI_MODEL
from src.utils import normalize_entity, save_json


EXTRACTION_SYSTEM_PROMPT = """Bạn là chuyên gia trích xuất Knowledge Graph từ văn bản.
Nhiệm vụ: đọc đoạn văn và trả về danh sách bộ ba (subject, predicate, object).

Quy tắc:
- subject và object là THỰC THỂ (công ty, người, sản phẩm, địa điểm, năm, chỉ số).
- predicate là QUAN HỆ viết HOA, dùng dấu gạch dưới (ví dụ: FOUNDED_BY, HAS_CEO, LOCATED_IN).
- Thuộc tính đơn lẻ (màu, giá...) gắn vào object dạng literal nếu cần.
- Tách nhiều quan hệ nếu một câu có nhiều thông tin.
- Chỉ trích xuất thông tin có trong văn bản, không suy diễn.

Trả về JSON thuần:
{"triples": [{"subject": "...", "predicate": "...", "object": "..."}]}
"""


@dataclass
class ExtractionStats:
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0
    documents_processed: int = 0


@dataclass
class TripleExtractor:
    model_name: str = OPENAI_MODEL
    stats: ExtractionStats = field(default_factory=ExtractionStats)

    def __post_init__(self) -> None:
        if not OPENAI_API_KEY:
            raise ValueError(
                "Thiếu OPENAI_API_KEY. Sao chép .env.example thành .env và điền API key."
            )
        self.llm = ChatOpenAI(
            model=self.model_name,
            api_key=OPENAI_API_KEY,
            temperature=0,
        )

    def extract_from_text(self, text: str) -> list[dict[str, str]]:
        """Trích xuất triples từ một đoạn văn."""
        # Giới hạn độ dài để tiết kiệm token
        snippet = text[:4000]
        messages = [
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Trích xuất triples từ văn bản sau:\n\n{snippet}"
            ),
        ]
        start = time.perf_counter()
        response = self.llm.invoke(messages)
        elapsed = time.perf_counter() - start
        self.stats.elapsed_seconds += elapsed
        self.stats.documents_processed += 1

        usage = getattr(response, "usage_metadata", None) or {}
        self.stats.prompt_tokens += int(usage.get("input_tokens", 0))
        self.stats.completion_tokens += int(usage.get("output_tokens", 0))
        self.stats.total_tokens += int(usage.get("total_tokens", 0))

        return self._parse_triples(response.content)

    def extract_from_corpus(
        self, documents: list[dict[str, str]], show_progress: bool = True
    ) -> list[dict[str, Any]]:
        """Trích xuất triples từ toàn bộ corpus."""
        from tqdm import tqdm

        all_triples: list[dict[str, Any]] = []
        iterator = documents
        if show_progress:
            iterator = tqdm(documents, desc="Extracting triples")

        for doc in iterator:
            triples = self.extract_from_text(doc["text"])
            for t in triples:
                all_triples.append(
                    {
                        "subject": normalize_entity(t["subject"]),
                        "predicate": t["predicate"].upper().replace(" ", "_"),
                        "object": normalize_entity(t["object"]),
                        "source_doc": doc["id"],
                    }
                )
        return all_triples

    def _parse_triples(self, content: str) -> list[dict[str, str]]:
        content = content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        try:
            data = json.loads(content)
            return data.get("triples", [])
        except json.JSONDecodeError:
            return []

    def save_triples(self, triples: list[dict], path) -> None:
        save_json(path, {"triples": triples, "stats": self.stats.__dict__})
