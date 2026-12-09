"""Tiện ích chuẩn hóa tên văn bản luật và tokenizer pháp lý tiếng Việt dùng chung."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from .constants import LAW_CANONICAL_NAMES, UNACCENTED_FIXES

# Regex bảo toàn các thực thể pháp lý đặc thù tiếng Việt
RE_DOC_CODE = re.compile(r"\b\d+/\d{4}/[a-zđ0-9-]+\b", re.IGNORECASE)
RE_NUMBER_DOT = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")
RE_ARTICLE_REF = re.compile(r"\b(điều|khoản)\s+(\d+[a-z]?)\b", re.IGNORECASE)
RE_WORD_TOKEN = re.compile(r"[0-9a-zà-ỹđ]+", re.IGNORECASE)


def fix_law_names_in_text(text: Optional[str]) -> Optional[str]:
    """Chuyển các vết tên luật không dấu cũ về tên tiếng Việt có dấu chuẩn."""
    if text is None:
        return None
    out = text
    for bad, good in UNACCENTED_FIXES:
        out = out.replace(bad, good)
    out = out.replace("Nghị định 168/2024/NĐ-CP (168/2024/NĐ-CP)", "Nghị định 168/2024/NĐ-CP")
    return out


def canonical_law_name(so_hieu: str, fallback: str = "") -> str:
    """Ánh xạ `so_hieu` sang tên văn bản tiếng Việt có dấu chuẩn."""
    sh = (so_hieu or "").strip()
    if sh in LAW_CANONICAL_NAMES:
        return LAW_CANONICAL_NAMES[sh]
    return fix_law_names_in_text(fallback) or ""


def tokenize_vietnamese_legal(text: str) -> list[str]:
    """
    Tokenizer tiếng Việt chuyên biệt cho văn bản quy phạm pháp luật (dùng cho BM25 & đo lexical overlap):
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

    for m in RE_DOC_CODE.finditer(norm):
        tokens.append(m.group(0))

    for m in RE_NUMBER_DOT.finditer(norm):
        val = m.group(0)
        tokens.append(val)
        tokens.append(val.replace(".", ""))

    for m in RE_ARTICLE_REF.finditer(norm):
        tokens.append(f"{m.group(1)}_{m.group(2)}")

    tokens.extend(RE_WORD_TOKEN.findall(norm))
    return tokens
