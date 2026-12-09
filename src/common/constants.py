"""Hằng số và đường dẫn chuẩn dùng chung cho cả 2 Pipeline của Vietnam Legal AI."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR / ".env"
KB_PATH = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DATASET_DIR = BASE_DIR / "data" / "dataset"
INDEX_DIR = BASE_DIR / "data" / "index"

# Nguồn sự thật duy nhất (Single Source of Truth) cho tên tiếng Việt có dấu của 11 văn bản luật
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

# Các cụm tên luật không dấu cũ cần chuẩn hóa trong văn bản sinh tự động
UNACCENTED_FIXES: tuple[tuple[str, str], ...] = (
    ("Luat Trat tu ATDialog...", "Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)."),
    ("Nghi dinh 168 2024 xu phat giao thong (168/2024/NĐ-CP)", "Nghị định 168/2024/NĐ-CP"),
    ("Nghi dinh 168 2024 xu phat giao thong", "Nghị định 168/2024/NĐ-CP"),
    ("Bo luat To tung hinh su 2015", "Bộ luật Tố tụng hình sự 2015"),
    ("Bo luat Hinh su 2015", "Bộ luật Hình sự 2015"),
    ("Bo luat Dan su 2015", "Bộ luật Dân sự 2015"),
    ("Luat Trat tu ATGT duong bo 2024", "Luật Trật tự, an toàn giao thông đường bộ 2024"),
    ("Luat Kham benh chua benh 2023", "Luật Khám bệnh, chữa bệnh 2023"),
    ("Luat Doanh nghiep 2020", "Luật Doanh nghiệp 2020"),
    ("Luat Thuong mai 2005", "Luật Thương mại 2005"),
    ("Luat Duong bo 2024", "Luật Đường bộ 2024"),
    ("Luat Dau tu 2025", "Luật Đầu tư 2025"),
    ("Luat Phong benh 2025", "Luật Phòng bệnh 2025"),
)
