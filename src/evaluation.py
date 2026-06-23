"""Bước 4: Đánh giá và so sánh Flat RAG vs GraphRAG."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.flat_rag import FlatRAG
from src.graph_rag import GraphRAG
from src.utils import load_json, save_json


def run_benchmark(
    questions: list[dict],
    graph_rag: GraphRAG,
    flat_rag: FlatRAG,
    output_path: Path,
) -> pd.DataFrame:
    """Chạy benchmark 20 câu hỏi trên cả hai hệ thống."""
    rows: list[dict] = []

    for i, item in enumerate(questions, 1):
        question = item["question"]
        expected = item.get("expected_answer", "")
        category = item.get("category", "general")

        # GraphRAG
        t0 = time.perf_counter()
        g_result = graph_rag.query(question)
        g_time = time.perf_counter() - t0

        # Flat RAG
        t0 = time.perf_counter()
        f_result = flat_rag.query(question)
        f_time = time.perf_counter() - t0

        rows.append(
            {
                "id": i,
                "question": question,
                "category": category,
                "expected_answer": expected,
                "graphrag_answer": g_result["answer"],
                "graphrag_entity": g_result.get("entity", ""),
                "graphrag_time_sec": round(g_time, 2),
                "flatrag_answer": f_result["answer"],
                "flatrag_time_sec": round(f_time, 2),
                "notes": item.get("notes", ""),
            }
        )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def load_benchmark_questions(path: Path) -> list[dict]:
    data = load_json(path)
    return data["questions"]
