"""Tiện ích dùng chung (hằng số, I/O JSONL, chuẩn hóa văn bản luật) cho cả 2 Pipeline."""

from .constants import (
    BASE_DIR,
    DATASET_DIR,
    ENV_FILE,
    INDEX_DIR,
    KB_PATH,
    LAW_CANONICAL_NAMES,
    UNACCENTED_FIXES,
)
from .io_utils import (
    load_env_file,
    load_json_optional,
    load_jsonl,
    setup_logging,
    write_jsonl,
)
from .text_utils import (
    canonical_law_name,
    fix_law_names_in_text,
    tokenize_vietnamese_legal,
)

__all__ = [
    "BASE_DIR",
    "DATASET_DIR",
    "ENV_FILE",
    "INDEX_DIR",
    "KB_PATH",
    "LAW_CANONICAL_NAMES",
    "UNACCENTED_FIXES",
    "canonical_law_name",
    "fix_law_names_in_text",
    "load_env_file",
    "load_json_optional",
    "load_jsonl",
    "setup_logging",
    "tokenize_vietnamese_legal",
    "write_jsonl",
]
