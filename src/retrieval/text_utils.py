"""
Tiện ích tiền xử lý văn bản pháp lý dùng chung cho Giai đoạn 5 (Hybrid Retrieval).

Đảm bảo tính nhất quán tuyệt đối giữa bước lập chỉ mục (`build_index.py`) và bước truy vấn (`retriever.py`):
- Chuẩn hóa tên văn bản tiếng Việt có dấu theo `so_hieu` (khắc phục tên file không dấu trong `legal_kb.jsonl`).
- Xây dựng chuỗi `index_text` chuẩn theo `docs/pipeline_design.md`.
- Tokenizer tiếng Việt chuyên biệt cho BM25: giữ nguyên số hiệu văn bản (`168/2024/nđ-cp`),
  cụm điều/khoản (`điều_260`, `khoản_1`) và con số phạt tiền có dấu chấm phân cách (`18.000.000`).
- Tính SHA-256 checksum danh sách `chunk_id` để chống lệch thứ tự giữa `faiss.index`, `bm25.pkl`,
  `docstore.jsonl` và file embeddings xuất từ Colab Pro.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unicodedata
from typing import Iterable

# Bảng chuẩn hóa tên tiếng Việt có dấu chính thức cho 11 văn bản (đồng bộ 100% với `src/data/curate_qa.py`)
LAW_CANONICAL_NAMES: dict[str, str] = {
    "91/2015/QH13": "Bộ luật Dân sự 2015 (91/2015/QH13)",
    "100/2015/QH13": "Bộ luật Hình sự 2015 (100/2015/QH13)",
    "101/2015/QH13": "Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)",
    "36/2024/QH15": "Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)",
    "35/2024/QH15": "Luật Đường bộ 2024 (35/2024/QH15)",
    "168/2024/NĐ-CP": "Nghị định 168/2024/NĐ-CP",
    "59/2020/QH14": "Luật Doanh nghiệp 2020 (59/2020/QH14)",
    "36/2005/QH11": "Luật Thương mại 2005 (36/2005/QH11)",
    "143/2025/QH15": "Luật Đầu tư 2025 (143/2025/QH15)",
    "15/2023/QH15": "Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
    "114/2025/QH15": "Luật Phòng bệnh 2025 (114/2025/QH15)",
}

INDEX_TEXT_VERSION = "v1_canonical_law_name"

# Regex bảo toàn các thực thể pháp lý đặc thù tiếng Việt
RE_DOC_CODE = re.compile(r"\b\d+/\d{4}/[a-zđ0-9-]+\b", re.IGNORECASE)
RE_NUMBER_DOT = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")
RE_ARTICLE_REF = re.compile(r"\b(điều|khoản)\s+(\d+[a-z]?)\b", re.IGNORECASE)
RE_WORD_TOKEN = re.compile(r"[0-9a-zà-ỹđ]+", re.IGNORECASE)


def canonical_law_name(so_hieu: str, fallback: str = "") -> str:
    """Ánh xạ `so_hieu` sang tên văn bản tiếng Việt có dấu chuẩn."""
    sh = (so_hieu or "").strip()
    if sh in LAW_CANONICAL_NAMES:
        return LAW_CANONICAL_NAMES[sh]
    return (fallback or "").strip()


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


def tokenize_vietnamese_legal(text: str) -> list[str]:
    """
    Tokenizer tiếng Việt chuyên biệt cho BM25 trên văn bản quy phạm pháp luật:
    - Chuẩn hóa Unicode NFC và chuyển chữ thường.
    - Giữ nguyên cụm số hiệu văn bản (`168/2024/nđ-cp`, `100/2015/qh13`).
    - Giữ nguyên con số có dấu chấm phân cách (`18.000.000`) kèm dạng liền (`18000000`).
    - Giữ cụm ghép `điều_<số>` và `khoản_<số>` bên cạnh các token từ đơn để khớp chính xác điều luật.
    - Không loại bỏ hư từ phủ định (`không`, `chưa`, `trừ`) vì mang ý nghĩa pháp lý trực tiếp.
    """
    if not text or not text.strip():
        return []

    norm = unicodedata.normalize("NFC", text).lower()
    tokens: list[str] = []

    # 1. Trích số hiệu văn bản nguyên khối (ví dụ: 168/2024/nđ-cp)
    for m in RE_DOC_CODE.finditer(norm):
        tokens.append(m.group(0))

    # 2. Trích các số tiền có dấu chấm phân cách (ví dụ: 18.000.000 -> 18.000.000 & 18000000)
    for m in RE_NUMBER_DOT.finditer(norm):
        val = m.group(0)
        tokens.append(val)
        tokens.append(val.replace(".", ""))

    # 3. Trích cụm ghép điều/khoản (ví dụ: "điều 260" -> "điều_260", "điều 15a" -> "điều_15a")
    for m in RE_ARTICLE_REF.finditer(norm):
        tokens.append(f"{m.group(1)}_{m.group(2)}")

    # 4. Token hóa toàn văn bằng regex Unicode giữ dấu tiếng Việt
    tokens.extend(RE_WORD_TOKEN.findall(norm))
    return tokens


def compute_chunk_ids_sha256(chunk_ids: Iterable[str]) -> str:
    """Tính mã băm SHA-256 theo đúng thứ tự `chunk_id` để xác thực toàn vẹn chỉ mục."""
    h = hashlib.sha256()
    for cid in chunk_ids:
        h.update(str(cid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    """Đọc toàn bộ bản ghi từ file JSONL (bỏ qua dòng trống)."""
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(rows: Iterable[dict], path: Path) -> None:
    """Ghi danh sách dict ra file JSONL UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
