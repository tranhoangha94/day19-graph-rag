"""Tiện ích dùng chung."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import DATASET_DIR, MAX_DOCS_FOR_DEMO


def normalize_entity(name: str) -> str:
    """Chuẩn hóa tên thực thể để khử trùng lặp."""
    name = name.strip()
    name = re.sub(r"\s+", " ", name)
    return name.title() if name.isupper() or name.islower() else name


def load_corpus(dataset_dir: Path | None = None) -> list[dict[str, str]]:
    """Đọc toàn bộ tài liệu từ Tech Company / EV Corpus."""
    root = dataset_dir or DATASET_DIR
    docs: list[dict[str, str]] = []
    for path in sorted(root.glob("doc_*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        content = _extract_content(text)
        if not content.strip():
            continue
        docs.append(
            {
                "id": path.stem,
                "source": path.name,
                "text": content,
            }
        )
    if MAX_DOCS_FOR_DEMO > 0:
        docs = docs[:MAX_DOCS_FOR_DEMO]
    return docs


def _extract_content(raw: str) -> str:
    """Lấy phần Full Content từ file corpus."""
    marker = "Full Content:"
    if marker in raw:
        return raw.split(marker, 1)[1].strip()
    return raw.strip()


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
