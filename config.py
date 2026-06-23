"""Cấu hình chung cho GraphRAG Lab Day 19."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset" / "dataset"
OUTPUT_DIR = ROOT_DIR / "outputs"
DATA_DIR = ROOT_DIR / "data"

OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# Đường dẫn file output
TRIPLES_PATH = OUTPUT_DIR / "triples.json"
GRAPH_PATH = OUTPUT_DIR / "knowledge_graph.gpickle"
GRAPH_IMAGE_PATH = OUTPUT_DIR / "knowledge_graph.png"
BENCHMARK_RESULTS_PATH = OUTPUT_DIR / "benchmark_results.csv"
COST_REPORT_PATH = OUTPUT_DIR / "cost_report.json"
CHROMA_DIR = OUTPUT_DIR / "chroma_db"

# Tham số pipeline
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
GRAPH_HOP_DEPTH = 2
MAX_DOCS_FOR_DEMO = int(os.getenv("MAX_DOCS_FOR_DEMO", "0"))  # 0 = tất cả
