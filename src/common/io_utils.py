"""Tiện ích đọc/ghi JSONL, nạp `.env` và cấu hình logging dùng chung cho toàn dự án."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterable, Optional

from .constants import ENV_FILE


def setup_logging(name: str, verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def load_env_file(env_path: Path = ENV_FILE) -> None:
    """Nạp biến môi trường từ `.env` (ưu tiên `python-dotenv`, fallback parser thuần Python)."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
        return
    except ImportError:
        pass

    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def load_jsonl(path: Path, *, missing_ok: bool = False) -> list[dict]:
    """Đọc toàn bộ bản ghi từ file JSONL UTF-8 (bỏ qua dòng trống)."""
    if not path.exists():
        if missing_ok:
            return []
        raise FileNotFoundError(f"Khong tim thay file: {path}")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json_optional(path: Path) -> Optional[dict]:
    """Đọc file JSON tùy chọn; trả về `None` nếu file chưa tồn tại."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(rows: Iterable[dict], path: Path) -> None:
    """Ghi danh sách dict ra JSONL UTF-8 với LF (`\\n`) tương thích Linux / Hugging Face Hub."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
