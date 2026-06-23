# LAB DAY 19: Xây dựng hệ thống GraphRAG với Tech Company Corpus

Hướng dẫn thực hiện bài lab GraphRAG — so sánh **Flat RAG** và **GraphRAG** trên bộ dữ liệu ngành xe điện Mỹ (EV Corpus).

---

## Mục tiêu bài học

1. Hiểu quy trình trích xuất **Entity** và **Relation** từ văn bản thô
2. Làm quen **NetworkX**, **Neo4j**, và khái niệm **NodeRAG**
3. Xây dựng pipeline GraphRAG hoàn chỉnh: **Indexing → Construction → Multi-hop Querying**
4. Đánh giá và so sánh độ chính xác giữa Flat RAG và GraphRAG

---

## Cấu trúc codebase

```
Day19/
├── INSTRUCTIONS.md          # File này
├── requirements.txt
├── .env.example             # Sao chép thành .env
├── config.py                # Cấu hình chung
├── main.py                  # CLI chính
├── dataset/dataset/         # 70 tài liệu EV Corpus (doc_1.txt ... doc_70.txt)
├── data/
│   ├── benchmark_questions.json   # 20 câu hỏi benchmark
│   └── sample_triples.json        # Triples mẫu (chạy offline)
├── outputs/                 # Kết quả sinh ra
│   ├── triples.json
│   ├── knowledge_graph.gpickle
│   ├── knowledge_graph.png
│   ├── benchmark_results.csv
│   └── cost_report.json
└── src/
    ├── extraction.py        # Bước 1: LLM trích xuất triples
    ├── graph_builder.py     # Bước 2A: NetworkX
    ├── neo4j_builder.py     # Bước 2B: Neo4j (tùy chọn)
    ├── graph_rag.py         # Bước 3: GraphRAG querying
    ├── flat_rag.py          # Flat RAG (ChromaDB)
    ├── evaluation.py        # Bước 4: Benchmark
    └── visualization.py     # Vẽ đồ thị
```

---

## PHẦN 1: Nghiên cứu và chuẩn bị

### 1.1. Quy trình xử lý dữ liệu đồ thị

Trả lời các câu hỏi sau (ghi vào báo cáo):

**Câu 1 — Entity Extraction:** LLM phân biệt Entity (Node) và Attribute như thế nào?

| Khía cạnh | Entity (Node) | Attribute |
|-----------|---------------|-----------|
| Bản chất | Đối tượng độc lập, có thể có quan hệ | Thuộc tính mô tả một entity |
| Ví dụ | `Tesla`, `Nikola Corporation`, `Michael Lohscheller` | `51.3%`, `$55,167`, `2015` |
| Trong đồ thị | Trở thành node, có thể nối với node khác | Thường là object literal hoặc property của edge |
| Prompt LLM | Yêu cầu trích xuất chủ thể–quan hệ–đối tượng có thể liên kết | Chỉ gắn vào triple khi mang thông tin quan hệ (vd: `FOUNDED_IN → 2015`) |

**Câu 2 — Graph Construction:** Tại sao deduplication quan trọng?

- Tránh node trùng: `Tesla` / `tesla` / `Tesla Inc.` → một node
- Giảm nhiễu khi traverse BFS multi-hop
- Tăng độ chính xác retrieval: quan hệ không bị phân tán trên nhiều node
- Codebase dùng `normalize_entity()` trong `src/utils.py` và `MERGE` trong Neo4j

**Câu 3 — Query Answering:** BFS graph traversal khác vector search thế nào?

| | BFS (GraphRAG) | Vector Search (Flat RAG) |
|---|----------------|--------------------------|
| Cơ chế | Đi theo cạnh từ entity gốc, N-hop | Tìm chunk embedding gần nhất |
| Điểm mạnh | Multi-hop reasoning, quan hệ rõ ràng | Nhanh, đơn giản, semantic similarity |
| Điểm yếu | Phụ thuộc chất lượng graph | Có thể bỏ sót thông tin liên quan ở chunk khác |
| Ví dụ | Tesla → MARKET_SHARE → 51.3% + SALES_CHANGE → -13.3% | Có thể chỉ retrieve chunk nói về market share |

### 1.2. Công cụ cần tìm hiểu

| Tool | Vai trò | File liên quan |
|------|---------|----------------|
| **NetworkX** | Đồ thị in-memory, BFS, visualization | `src/graph_builder.py` |
| **Neo4j** | Graph database, Cypher, Bloom/Browser | `src/neo4j_builder.py` |
| **NodeRAG** | Framework GraphRAG all-in-one (tham khảo) | Xem [NodeRAG docs](https://terry-xu-666.github.io/NodeRAG_web/) |

---

## PHẦN 2: Cài đặt môi trường

### Bước 1 — Clone / mở project

```bash
cd d:\AI\Day19
```

### Bước 2 — Tạo virtual environment (khuyến nghị)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac
```

### Bước 3 — Cài thư viện

```bash
pip install -r requirements.txt
```

**Nếu lỗi `No matching distribution found for openai`** (thường do mạng/PyPI), thử mirror:

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

Hoặc nâng pip trước:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> `openai>=1.3` là đủ cho lab này. Không cần bản 1.40+.

Thư viện chính: `networkx`, `matplotlib`, `neo4j`, `openai`, `langchain`, `chromadb`, `pandas`

### Bước 4 — Cấu hình API key

```bash
copy .env.example .env
```

Mở `.env` và điền:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

### Bước 5 — Neo4j (tùy chọn)

Chạy Neo4j qua Docker:

```bash
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/your-password neo4j:latest
```

Cập nhật `.env`:

```
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password
```

Truy cập giao diện: http://localhost:7474

---

## PHẦN 3: Hướng dẫn thực hiện từng bước

### Bước 1: Trích xuất Entity và Relation (Indexing)

LLM đọc corpus và chuyển thành triples `(Subject, Predicate, Object)`.

**Ví dụ (theo đề bài):**

```
Input:  "OpenAI được thành lập bởi Sam Altman và Elon Musk vào năm 2015."
Output: (OpenAI, FOUNDED_BY, Sam Altman)
        (OpenAI, FOUNDED_BY, Elon Musk)
        (OpenAI, FOUNDED_IN, 2015)
```

**Chạy trên corpus thật (cần OpenAI API):**

```bash
# Toàn bộ 70 docs (~ tốn nhiều token)
python main.py extract

# Tiết kiệm token: chỉ 5 docs đầu
python main.py extract --sample

# Bỏ qua nếu đã chạy rồi
python main.py extract --use-cache
```

**Chạy offline (không cần API) — dùng triples mẫu:**

```bash
python main.py extract --from-sample
```

Kết quả: `outputs/triples.json`

---

### Bước 2: Xây dựng đồ thị (Construction)

Chọn một trong ba hướng:

| Option | Lệnh | Khi nào dùng |
|--------|------|--------------|
| **A — NetworkX** | `python main.py build-graph` | Jupyter, offline, học thuật toán |
| **B — Neo4j** | `python main.py build-graph --backend neo4j` | Cần visualize trong Bloom/Browser |
| **C — NodeRAG** | Tham khảo docs riêng | All-in-one, production |

**NetworkX (mặc định):**

```bash
python main.py build-graph
```

**Neo4j:**

```bash
python main.py build-graph --backend neo4j
```

Kết quả: `outputs/knowledge_graph.gpickle`

**Vẽ đồ thị (deliverable screenshot):**

```bash
python main.py visualize
```

→ `outputs/knowledge_graph.png`

---

### Bước 3: Querying (GraphRAG)

Logic pipeline (`src/graph_rag.py`):

1. Nhận câu hỏi người dùng
2. Trích xuất entity chính (vd: `Tesla`, `Nikola`)
3. Tìm node trong graph → **BFS 2-hop**
4. Textualize subgraph thành văn bản
5. Gửi context + câu hỏi cho LLM

**Truy vấn GraphRAG:**

```bash
python main.py query "Tesla chiếm bao nhiêu phần trăm thị phần EV tại Mỹ Q1 2024?" --method graph
```

**Truy vấn Flat RAG (cần index trước):**

```bash
python main.py index-flat
python main.py query "Tesla chiếm bao nhiêu phần trăm thị phần EV tại Mỹ Q1 2024?" --method flat
```

---

### Bước 4: Đánh giá (Evaluation)

Chạy **20 câu hỏi benchmark** trên cả hai hệ thống:

```bash
python main.py benchmark
```

Kết quả: `outputs/benchmark_results.csv`

| Cột | Ý nghĩa |
|-----|---------|
| `question` | Câu hỏi |
| `expected_answer` | Đáp án tham chiếu |
| `graphrag_answer` | Trả lời GraphRAG |
| `flatrag_answer` | Trả lời Flat RAG |
| `graphrag_time_sec` | Thời gian GraphRAG |
| `flatrag_time_sec` | Thời gian Flat RAG |

**Nhiệm vụ sinh viên:** Ghi nhận các trường hợp Flat RAG **hallucinate** nhưng GraphRAG đúng (đặc biệt câu multi-hop).

---

### Chạy toàn bộ pipeline một lệnh

```bash
# Offline demo (sample triples, không tốn token extraction)
python main.py pipeline --from-sample

# Production (cần API, 5 docs mẫu)
python main.py pipeline --sample

# Production đầy đủ (70 docs)
python main.py pipeline
```

---

## PHẦN 4: Đề xuất công cụ

| Mục tiêu | Tool gợi ý | Lý do |
|----------|------------|-------|
| Dễ bắt đầu | **NodeRAG** / NetworkX trong repo này | Logic GraphRAG tích hợp sẵn, không cần DB |
| Trực quan hóa tốt nhất | **Neo4j** + Bloom | Giao diện đồ họa, thấy rõ kết nối |
| Nghiên cứu thuật toán | **NetworkX** | Can thiệp sâu BFS, PageRank, community detection |

---

## PHẦN 5: Deliverables (Bài nộp)

### 1. Source Code
- File `.py` hoặc `.ipynb` — repo này đã có `main.py` + `src/`
- Sinh viên có thể chuyển sang Jupyter Notebook nếu giảng viên yêu cầu

### 2. Knowledge Graph Visualization
- Screenshot từ `outputs/knowledge_graph.png` (Matplotlib)
- Hoặc screenshot Neo4j Browser sau khi chạy `--backend neo4j`

### 3. Bảng so sánh 20 câu benchmark
- File `outputs/benchmark_results.csv`
- Bổ sung cột đánh giá: `graphrag_correct`, `flatrag_correct`, `winner`

### 4. Phân tích chi phí
- File `outputs/cost_report.json` — token và thời gian giai đoạn indexing
- Ghi vào báo cáo:
  - Tổng token extraction
  - Thời gian build graph
  - So sánh chi phí GraphRAG vs Flat RAG per query

---

## Gợi ý xử lý sự cố

| Lỗi | Cách xử lý |
|-----|------------|
| `Thiếu OPENAI_API_KEY` | Tạo file `.env` từ `.env.example` |
| `Đồ thị rỗng` | Chạy lại `extract` hoặc dùng `--from-sample` |
| Neo4j connection refused | Kiểm tra Docker/Neo4j Desktop đang chạy |
| `max_tokens_per_request` khi `index-flat` | Đã fix batch embedding; chạy lại `python main.py index-flat` |
| Ảnh đồ thị quá đông | `python main.py visualize --max-nodes 40` |

---

## Tham khảo thêm

- [NetworkX Documentation](https://networkx.org/documentation/stable/)
- [Neo4j Cypher Manual](https://neo4j.com/docs/cypher-manual/current/)
- [NodeRAG Paper & Docs](https://terry-xu-666.github.io/NodeRAG_web/)
- [LangChain Docs](https://python.langchain.com/)
