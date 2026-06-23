"""Flat RAG: Vector search với ChromaDB."""
from __future__ import annotations

import shutil
from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)


ANSWER_SYSTEM_PROMPT = """Bạn là trợ lý trả lời câu hỏi dựa trên ngữ cảnh được cung cấp.
Chỉ dùng thông tin trong ngữ cảnh. Nếu không đủ thông tin, nói rõ.
Trả lời ngắn gọn, chính xác."""


class FlatRAG:
    """Flat RAG chuẩn: chunk → embed → vector search → LLM."""

    def __init__(self, persist_dir=None) -> None:
        self.persist_dir = str(persist_dir or CHROMA_DIR)
        self.embeddings = OpenAIEmbeddings(
            api_key=OPENAI_API_KEY,
            model=EMBEDDING_MODEL,
            chunk_size=EMBEDDING_BATCH_SIZE,
        )
        self.llm = ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=0,
        )
        self.vectorstore: Chroma | None = None

    def index_documents(
        self, documents: list[dict[str, str]], batch_size: int = EMBEDDING_BATCH_SIZE
    ) -> None:
        """Index corpus vào ChromaDB theo batch (tránh vượt giới hạn token/request)."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        docs = [
            Document(
                page_content=doc["text"],
                metadata={"source": doc["source"], "doc_id": doc["id"]},
            )
            for doc in documents
        ]
        chunks = splitter.split_documents(docs)
        print(f"Tổng {len(chunks)} chunks từ {len(documents)} tài liệu.")

        persist_path = Path(self.persist_dir)
        if persist_path.exists():
            shutil.rmtree(persist_path)

        self.vectorstore = None
        for i in tqdm(range(0, len(chunks), batch_size), desc="Indexing Flat RAG"):
            batch = chunks[i : i + batch_size]
            if self.vectorstore is None:
                self.vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=self.embeddings,
                    persist_directory=self.persist_dir,
                )
            else:
                self.vectorstore.add_documents(batch)

        print(f"Đã index xong → {self.persist_dir}")

    def load_index(self) -> None:
        self.vectorstore = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings,
        )

    def retrieve_context(self, question: str, k: int = 4) -> str:
        if not self.vectorstore:
            raise RuntimeError("Chưa index. Chạy index-flat trước.")
        results = self.vectorstore.similarity_search(question, k=k)
        parts = []
        for i, doc in enumerate(results, 1):
            parts.append(
                f"[Chunk {i} | {doc.metadata.get('source', '')}]\n{doc.page_content}"
            )
        return "\n\n".join(parts)

    def query(self, question: str, k: int = 4) -> dict:
        context = self.retrieve_context(question, k=k)
        messages = [
            SystemMessage(content=ANSWER_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Câu hỏi: {question}\n\nNgữ cảnh:\n{context}\n\nTrả lời:"
            ),
        ]
        response = self.llm.invoke(messages)
        return {
            "question": question,
            "context": context,
            "answer": response.content,
            "method": "flat_rag",
        }
