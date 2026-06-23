"""CLI chính cho GraphRAG Lab Day 19."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Windows console UTF-8
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Đảm bảo import từ root project
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    BENCHMARK_RESULTS_PATH,
    COST_REPORT_PATH,
    DATA_DIR,
    GRAPH_IMAGE_PATH,
    GRAPH_PATH,
    TRIPLES_PATH,
)
from src.evaluation import load_benchmark_questions, run_benchmark
from src.extraction import TripleExtractor
from src.flat_rag import FlatRAG
from src.graph_builder import KnowledgeGraphBuilder
from src.graph_rag import GraphRAG
from src.utils import load_corpus, load_json, save_json


def cmd_extract(args: argparse.Namespace) -> None:
    if getattr(args, "from_sample", False):
        sample = DATA_DIR / "sample_triples.json"
        data = load_json(sample)
        save_json(TRIPLES_PATH, data)
        print(f"Đã copy sample triples ({len(data['triples'])} triples) → {TRIPLES_PATH}")
        return

    if args.use_cache and TRIPLES_PATH.exists():
        print(f"Đã có cache tại {TRIPLES_PATH}, bỏ qua extraction.")
        return

    docs = load_corpus()
    print(f"Đọc {len(docs)} tài liệu từ corpus.")

    if args.sample:
        docs = docs[:5]
        print("Chế độ sample: chỉ xử lý 5 tài liệu đầu.")

    extractor = TripleExtractor()
    triples = extractor.extract_from_corpus(docs)
    extractor.save_triples(triples, TRIPLES_PATH)

    cost = {
        "phase": "indexing_extraction",
        "documents_processed": extractor.stats.documents_processed,
        "total_tokens": extractor.stats.total_tokens,
        "prompt_tokens": extractor.stats.prompt_tokens,
        "completion_tokens": extractor.stats.completion_tokens,
        "elapsed_seconds": round(extractor.stats.elapsed_seconds, 2),
        "triples_extracted": len(triples),
    }
    if COST_REPORT_PATH.exists():
        report = load_json(COST_REPORT_PATH)
    else:
        report = {}
    report["extraction"] = cost
    save_json(COST_REPORT_PATH, report)

    print(f"Trích xuất {len(triples)} triples → {TRIPLES_PATH}")
    print(f"Token: {extractor.stats.total_tokens} | Thời gian: {extractor.stats.elapsed_seconds:.1f}s")


def cmd_build_graph(args: argparse.Namespace) -> None:
    if not TRIPLES_PATH.exists():
        print("Chưa có triples. Chạy: python main.py extract")
        sys.exit(1)

    data = load_json(TRIPLES_PATH)
    triples = data["triples"]
    builder = KnowledgeGraphBuilder()
    builder.add_triples(triples)
    builder.save(GRAPH_PATH)

    stats = builder.get_stats()
    print(f"Đồ thị: {stats['num_nodes']} nodes, {stats['num_edges']} edges → {GRAPH_PATH}")

    if args.backend == "neo4j":
        from src.neo4j_builder import Neo4jGraphStore

        store = Neo4jGraphStore()
        store.clear()
        store.import_triples(triples)
        store.close()
        print("Đã import vào Neo4j.")


def cmd_visualize(args: argparse.Namespace) -> None:
    if not GRAPH_PATH.exists():
        print("Chưa có đồ thị. Chạy: python main.py build-graph")
        sys.exit(1)

    builder = KnowledgeGraphBuilder()
    builder.load(GRAPH_PATH)
    from src.visualization import visualize_graph

    visualize_graph(builder, GRAPH_IMAGE_PATH, max_nodes=args.max_nodes)
    print(f"Đã lưu ảnh đồ thị → {GRAPH_IMAGE_PATH}")


def cmd_index_flat(args: argparse.Namespace) -> None:
    docs = load_corpus()
    flat = FlatRAG()
    flat.index_documents(docs)
    print("Đã index Flat RAG (ChromaDB).")


def cmd_query(args: argparse.Namespace) -> None:
    if not GRAPH_PATH.exists():
        print("Chưa có đồ thị. Chạy: python main.py build-graph")
        sys.exit(1)

    builder = KnowledgeGraphBuilder()
    builder.load(GRAPH_PATH)

    neo4j_store = None
    if args.backend == "neo4j":
        from src.neo4j_builder import Neo4jGraphStore

        neo4j_store = Neo4jGraphStore()

    if args.method == "graph":
        rag = GraphRAG(graph=builder, neo4j_store=neo4j_store)
    else:
        rag = FlatRAG()
        rag.load_index()

    result = rag.query(args.question)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_benchmark(args: argparse.Namespace) -> None:
    questions_path = Path(args.questions) if args.questions else DATA_DIR / "benchmark_questions.json"
    questions = load_benchmark_questions(questions_path)

    builder = KnowledgeGraphBuilder()
    builder.load(GRAPH_PATH)

    flat = FlatRAG()
    flat.load_index()

    graph_rag = GraphRAG(graph=builder)
    df = run_benchmark(questions, graph_rag, flat, BENCHMARK_RESULTS_PATH)

    print(f"Hoàn thành benchmark {len(df)} câu hỏi → {BENCHMARK_RESULTS_PATH}")
    print(df[["id", "question", "graphrag_time_sec", "flatrag_time_sec"]].to_string(index=False))


def cmd_pipeline(args: argparse.Namespace) -> None:
    """Chạy toàn bộ pipeline: extract → build → visualize → index flat → benchmark."""
    cmd_extract(args)
    cmd_build_graph(args)
    cmd_visualize(args)
    cmd_index_flat(args)
    if not args.skip_benchmark:
        cmd_benchmark(args)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GraphRAG Lab Day 19 - Tech/EV Company Corpus"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="Bước 1: Trích xuất triples bằng LLM")
    p_extract.add_argument("--sample", action="store_true", help="Chỉ 5 docs (tiết kiệm token)")
    p_extract.add_argument("--use-cache", action="store_true", help="Bỏ qua nếu đã có triples.json")
    p_extract.add_argument("--from-sample", action="store_true", help="Dùng sample_triples.json (không cần API)")
    p_extract.set_defaults(func=cmd_extract)

    p_build = sub.add_parser("build-graph", help="Bước 2: Xây dựng Knowledge Graph")
    p_build.add_argument(
        "--backend",
        choices=["networkx", "neo4j"],
        default="networkx",
        help="NetworkX (mặc định) hoặc Neo4j",
    )
    p_build.set_defaults(func=cmd_build_graph)

    p_viz = sub.add_parser("visualize", help="Vẽ đồ thị PNG")
    p_viz.add_argument("--max-nodes", type=int, default=60)
    p_viz.set_defaults(func=cmd_visualize)

    p_flat = sub.add_parser("index-flat", help="Index corpus cho Flat RAG")
    p_flat.set_defaults(func=cmd_index_flat)

    p_query = sub.add_parser("query", help="Truy vấn đơn")
    p_query.add_argument("question", type=str)
    p_query.add_argument("--method", choices=["graph", "flat"], default="graph")
    p_query.add_argument("--backend", choices=["networkx", "neo4j"], default="networkx")
    p_query.set_defaults(func=cmd_query)

    p_bench = sub.add_parser("benchmark", help="Bước 4: So sánh 20 câu hỏi")
    p_bench.add_argument("--questions", type=str, default="")
    p_bench.set_defaults(func=cmd_benchmark)

    p_all = sub.add_parser("pipeline", help="Chạy toàn bộ pipeline")
    p_all.add_argument("--sample", action="store_true")
    p_all.add_argument("--use-cache", action="store_true")
    p_all.add_argument("--from-sample", action="store_true")
    p_all.add_argument("--skip-benchmark", action="store_true")
    p_all.set_defaults(func=cmd_pipeline)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
