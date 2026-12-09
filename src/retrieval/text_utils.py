"""
Tiện ích tiền xử lý văn bản pháp lý chuyên biệt cho Pipeline II — Stage 6 (Hybrid Retrieval).

Re-export các hằng số & tiện ích dùng chung từ `src.common` để bảo toàn 100% tương thích ngược,
đồng thời cung cấp logic đặc thù của Retrieval:
- Xây dựng chuỗi `index_text` chuẩn theo `docs/pipeline_design.md`.
- Tính SHA-256 checksum danh sách `chunk_id` để chống lệch thứ tự giữa `faiss.index`, `bm25.pkl`,
  `docstore.jsonl` và file embeddings xuất từ Colab Pro.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from typing import Iterable

try:
    from src.common import (
        LAW_CANONICAL_NAMES,
        canonical_law_name,
        load_jsonl as _common_load_jsonl,
        tokenize_vietnamese_legal,
        write_jsonl,
    )
except ImportError:
    _ROOT = str(Path(__file__).resolve().parents[2])
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from src.common import (  # type: ignore[no-redef]
        LAW_CANONICAL_NAMES,
        canonical_law_name,
        load_jsonl as _common_load_jsonl,
        tokenize_vietnamese_legal,
        write_jsonl,
    )

INDEX_TEXT_VERSION = "v1_canonical_law_name"


def load_jsonl(path: Path) -> list[dict]:
    """Đọc toàn bộ bản ghi từ file JSONL (trả về `[]` nếu file chưa tồn tại — tương thích ngược)."""
    return _common_load_jsonl(path, missing_ok=True)


def build_index_text(record: dict) -> str:
    """
    Ghép chuỗi `index_text` chuẩn thiết kế tại `docs/pipeline_design.md`:
        {law_name} | {article_number} | {action_summary} | Từ khóa: {keywords} | {raw_text}
    Sử dụng tên văn bản có dấu chuẩn hóa theo `so_hieu` để đồng bộ với truy vấn người dùng.
    """
    law_name = canonical_law_name(
        str(record.get("so_hieu") or ""),
        str(record.get("law_name") or ""),
    )
    article_number = str(record.get("article_number") or "").strip()
    action_summary = str(record.get("action_summary") or "").strip()
    raw_keywords = record.get("keywords") or []
    keywords = [str(kw).strip() for kw in raw_keywords if str(kw).strip()]
    raw_text = str(record.get("raw_text") or "").strip()

    parts: list[str] = []
    if law_name:
        parts.append(law_name)
    if article_number:
        parts.append(article_number)
    if action_summary:
        parts.append(action_summary)
    if keywords:
        parts.append(f"Từ khóa: {', '.join(keywords)}")
    if raw_text:
        parts.append(raw_text)

    return " | ".join(parts)


def compute_chunk_ids_sha256(chunk_ids: Iterable[str]) -> str:
    """Tính mã băm SHA-256 theo đúng thứ tự `chunk_id` để xác thực toàn vẹn chỉ mục."""
    h = hashlib.sha256()
    for cid in chunk_ids:
        h.update(str(cid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


__all__ = [
    "INDEX_TEXT_VERSION",
    "LAW_CANONICAL_NAMES",
    "build_index_text",
    "canonical_law_name",
    "compute_chunk_ids_sha256",
    "load_jsonl",
    "tokenize_vietnamese_legal",
    "write_jsonl",
]
