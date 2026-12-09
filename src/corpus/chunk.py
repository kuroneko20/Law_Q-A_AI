"""
Bước Chunking theo cấu trúc pháp lý Việt Nam: Phần -> Chương -> Mục -> Điều -> Khoản.

Nguyên tắc thiết kế (RAG / Legal Data Engineering):
- Tuyệt đối KHÔNG cắt theo số ký tự cố định gây đứt gãy điều luật.
- Dùng Regex neo đầu dòng để bám sát cây phân cấp: Phần -> Chương -> Mục -> Điều -> Khoản.
- Mỗi chunk đại diện cho đúng 1 Điều trọn vẹn hoặc 1 Khoản trọn vẹn (kèm các Điểm a, b, c... thuộc Khoản đó).
- Bơm ngữ cảnh phân cấp (Contextual Header) vào đầu mỗi chunk và lưu đầy đủ metadata
  để tối ưu truy hồi (hybrid search / metadata filtering) trong Vector DB.

Đầu vào : luat_clean_docx/<linh_vuc>/<ten_file>.docx
Đầu ra  :
  - luat_chunks/all_chunks.jsonl
  - luat_chunks/per_doc/<linh_vuc>/<ten_file>.jsonl
  - luat_chunks/chunk_stats.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import re
from statistics import median
from typing import Optional

from docx import Document

# ---------------------------------------------------------------------------
# Đường dẫn mặc định
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
IN_DIR = BASE_DIR / "luat_clean_docx"
OUT_DIR = BASE_DIR / "luat_chunks"

# ---------------------------------------------------------------------------
# Bộ Regex chuẩn cho cấu trúc văn bản quy phạm pháp luật Việt Nam
# ---------------------------------------------------------------------------
# Phần thứ nhất / Phần thứ hai / PHẦN I ... (hỗ trợ cả có dấu phân cách lẫn cách + TIÊU ĐỀ IN HOA cùng dòng)
RE_PHAN = re.compile(
    r"^(Phần\s+(?:thứ\s+[a-zA-ZÀ-ỹ]+|[IVXLCDM]+|\d+))\b(?:\s*[:.\-–]\s*(.*)|\s+([A-ZÀ-ỸĐ][A-ZÀ-ỸĐ0-9,\s/\-–()]{2,}))?$",
    re.IGNORECASE,
)

# Chương I / Chương II / Chương 1 ... (hỗ trợ cả "Chương XVII HỨA THƯỞNG..." không dấu chấm/hai chấm)
RE_CHUONG = re.compile(
    r"^Chương\s+([IVXLCDM]+|\d+)\b(?:\s*[:.\-–]\s*(.*)|\s+([A-ZÀ-ỸĐ][A-ZÀ-ỸĐ0-9,\s/\-–()]{2,}))?$",
    re.IGNORECASE,
)

# Mục 1 / Mục 2 / Mục I / Tiểu mục 1 ... (hỗ trợ cả "Mục 3 QUYỀN BỀ MẶT" không dấu chấm/hai chấm)
RE_MUC = re.compile(
    r"^(?:Tiểu\s+)?Mục\s+(\d+|[IVXLCDM]+)\b(?:\s*[:.\-–]\s*(.*)|\s+([A-ZÀ-ỸĐ][A-ZÀ-ỸĐ0-9,\s/\-–()]{2,}))?$",
    re.IGNORECASE,
)

# Điều 1. Phạm vi điều chỉnh | Điều 15a. ... | Điều 1 (tiêu đề ở dòng sau)
# Yêu cầu dấu `.` hoặc `:` hoặc kết thúc dòng ngay sau số Điều để tránh khớp nhầm câu trích dẫn "Điều 5 của Luật này..."
RE_DIEU = re.compile(
    r"^Điều\s+(\d+[a-z]?)(?:\s*[.:]\s*(.*)|\s*)$",
    re.IGNORECASE,
)

# Khoản: "1. Nội dung khoản..." (không khớp các số lớn như năm "2024. ...")
RE_KHOAN = re.compile(r"^(\d{1,3})\.\s+(.+)$")

# Dòng tiêu đề file do crawl.py tạo ở dòng 0: "Luat Duong bo 2024 (35/2024/QH15)"
RE_DOC_HEADER = re.compile(r"^(.+?)\s*\(([^()]+)\)\s*$")


@dataclass
class LegalChunk:
    chunk_id: str
    text: str  # Văn bản kèm ngữ cảnh phân cấp (dùng để embedding)
    raw_text: str  # Nội dung gốc của Điều/Khoản
    metadata: dict


def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("legal_chunker")


def _is_structural_heading(line: str) -> bool:
    return bool(
        RE_PHAN.match(line)
        or RE_CHUONG.match(line)
        or RE_MUC.match(line)
        or RE_DIEU.match(line)
    )


def _normalize_heading_with_next_line(
    label: str,
    inline_title: Optional[str],
    paragraphs: list[str],
    idx: int,
) -> tuple[str, int]:
    """
    Nếu dòng heading (Phần/Chương/Mục) chưa có tiêu đề cùng dòng và dòng kế tiếp
    không phải heading cấu trúc khác, gộp dòng kế tiếp làm tiêu đề.
    Trả về (full_heading, next_index).
    """
    inline = (inline_title or "").strip()
    if inline:
        return f"{label} - {inline}", idx + 1

    if idx + 1 < len(paragraphs):
        nxt = paragraphs[idx + 1]
        if not _is_structural_heading(nxt) and not RE_KHOAN.match(nxt) and len(nxt) <= 220:
            return f"{label} - {nxt}", idx + 2

    return label, idx + 1


def _build_context_prefix(
    ten_van_ban: str,
    so_hieu: str,
    phan: Optional[str],
    chuong: Optional[str],
    muc: Optional[str],
    dieu_header: str,
) -> str:
    parts = [f"{ten_van_ban} ({so_hieu})" if so_hieu else ten_van_ban]
    if phan:
        parts.append(phan)
    if chuong:
        parts.append(chuong)
    if muc:
        parts.append(muc)
    parts.append(dieu_header)
    return "[" + " | ".join(parts) + "]"


def _split_dieu_into_khoan(body_lines: list[str]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """
    Tách phần thân của một Điều thành:
    - intro_lines: các dòng dẫn trước Khoản 1 (nếu có)
    - khoans: danh sách [(khoan_so, [các dòng thuộc khoản đó gồm cả điểm a, b, c...])]
    Chỉ nhận diện Khoản khi số thứ tự bắt đầu hợp lý (1, 2, 3...) để tránh tách nhầm số ngẫu nhiên.
    """
    intro_lines: list[str] = []
    khoans: list[tuple[str, list[str]]] = []
    expected_next = 1

    for line in body_lines:
        m = RE_KHOAN.match(line)
        if m:
            num = int(m.group(1))
            # Chấp nhận số khoản tăng tuần tự (cho phép nhảy tối đa +1 phòng trường hợp luật sửa đổi bỏ 1 khoản)
            if num == expected_next or (khoans and expected_next <= num <= expected_next + 1):
                khoans.append((str(num), [line]))
                expected_next = num + 1
                continue

        if khoans:
            khoans[-1][1].append(line)
        else:
            intro_lines.append(line)

    return intro_lines, khoans


def chunk_docx_file(
    docx_path: Path,
    *,
    linh_vuc: str,
    strategy: str = "hybrid",
    max_dieu_chars: int = 1200,
) -> tuple[list[LegalChunk], dict]:
    """
    Đọc 1 file .docx và cắt thành danh sách LegalChunk theo cấu trúc:
    Phần -> Chương -> Mục -> Điều -> Khoản.

    strategy:
    - 'hybrid' : Giữ nguyên cả Điều nếu không có Khoản hoặc dài <= max_dieu_chars;
                 nếu Điều dài > max_dieu_chars và có >= 2 Khoản thì tách từng Khoản trọn vẹn.
    - 'khoan'  : Luôn tách xuống từng Khoản trọn vẹn nếu Điều có >= 2 Khoản.
    - 'dieu'   : Luôn giữ đúng 1 Điều trọn vẹn = 1 chunk.
    """
    doc = Document(str(docx_path))
    paragraphs = [" ".join(p.text.split()) for p in doc.paragraphs]
    paragraphs = [p for p in paragraphs if p]

    if not paragraphs:
        return [], {"file": str(docx_path), "dieu_count": 0, "chunk_count": 0}

    # Lấy tên văn bản & số hiệu từ dòng heading đầu tiên (nếu có)
    ten_van_ban = docx_path.stem.replace("_", " ")
    so_hieu = ""
    start_i = 0
    m_head = RE_DOC_HEADER.match(paragraphs[0])
    if m_head:
        ten_van_ban = m_head.group(1).strip()
        so_hieu = m_head.group(2).strip()
        start_i = 1

    current_phan: Optional[str] = None
    current_chuong: Optional[str] = None
    current_muc: Optional[str] = None

    # Cấu trúc trung gian: danh sách các Điều đã gom trọn vẹn
    articles: list[dict] = []
    current_article: Optional[dict] = None

    i = start_i
    n = len(paragraphs)
    while i < n:
        line = paragraphs[i]

        # 1. Kiểm tra Phần
        m_phan = RE_PHAN.match(line)
        if m_phan and len(line) <= 280 and not line.endswith(";") and (m_phan.group(3) is None or m_phan.group(3) == m_phan.group(3).upper()):
            label = m_phan.group(1).strip()
            inline_title = m_phan.group(2) or m_phan.group(3)
            current_phan, i = _normalize_heading_with_next_line(label, inline_title, paragraphs, i)
            current_chuong = None
            current_muc = None
            current_article = None
            continue

        # 2. Kiểm tra Chương
        m_chuong = RE_CHUONG.match(line)
        if m_chuong and len(line) <= 280 and not line.endswith(";") and (m_chuong.group(3) is None or m_chuong.group(3) == m_chuong.group(3).upper()):
            label = f"Chương {m_chuong.group(1)}"
            inline_title = m_chuong.group(2) or m_chuong.group(3)
            current_chuong, i = _normalize_heading_with_next_line(label, inline_title, paragraphs, i)
            current_muc = None
            current_article = None
            continue

        # 3. Kiểm tra Mục / Tiểu mục
        m_muc = RE_MUC.match(line)
        if m_muc and len(line) <= 280 and not line.endswith(";") and (m_muc.group(3) is None or m_muc.group(3) == m_muc.group(3).upper()):
            prefix = "Tiểu mục" if line.lower().startswith("tiểu") else "Mục"
            label = f"{prefix} {m_muc.group(1)}"
            inline_title = m_muc.group(2) or m_muc.group(3)
            current_muc, i = _normalize_heading_with_next_line(label, inline_title, paragraphs, i)
            current_article = None
            continue

        # 4. Kiểm tra Điều
        m_dieu = RE_DIEU.match(line)
        if m_dieu:
            dieu_so = m_dieu.group(1)
            dieu_title = (m_dieu.group(2) or "").strip()
            # Nếu dòng chỉ có "Điều 1" và tiêu đề nằm ở dòng tiếp theo
            if not dieu_title and i + 1 < n and not _is_structural_heading(paragraphs[i + 1]) and not RE_KHOAN.match(paragraphs[i + 1]):
                dieu_title = paragraphs[i + 1]
                i += 2
            else:
                i += 1

            dieu_header = f"Điều {dieu_so}. {dieu_title}".strip() if dieu_title else f"Điều {dieu_so}"
            current_article = {
                "phan": current_phan,
                "chuong": current_chuong,
                "muc": current_muc,
                "dieu_so": dieu_so,
                "dieu_tieu_de": dieu_title,
                "dieu_header": dieu_header,
                "body_lines": [],
            }
            articles.append(current_article)
            continue

        # 5. Nội dung bên trong Điều hiện tại
        if current_article is not None:
            current_article["body_lines"].append(line)
        i += 1

    # Chuyển danh sách Điều -> LegalChunk theo chiến lược đã chọn
    chunks: list[LegalChunk] = []
    slug = docx_path.stem
    dieu_chunks = 0
    khoan_chunks = 0

    for art in articles:
        body_lines: list[str] = art["body_lines"]
        full_raw = "\n".join([art["dieu_header"], *body_lines]).strip()
        prefix = _build_context_prefix(
            ten_van_ban,
            so_hieu,
            art["phan"],
            art["chuong"],
            art["muc"],
            art["dieu_header"],
        )

        intro_lines, khoans = _split_dieu_into_khoan(body_lines)
        should_split_khoan = (
            len(khoans) >= 2
            and (
                strategy == "khoan"
                or (strategy == "hybrid" and len(full_raw) > max_dieu_chars)
            )
        )

        if not should_split_khoan:
            dieu_chunks += 1
            text = f"{prefix}\n{full_raw}"
            chunks.append(
                LegalChunk(
                    chunk_id=f"{slug}__dieu_{art['dieu_so']}",
                    text=text,
                    raw_text=full_raw,
                    metadata={
                        "linh_vuc": linh_vuc,
                        "ten_van_ban": ten_van_ban,
                        "so_hieu": so_hieu,
                        "source_file": str(docx_path.relative_to(BASE_DIR)).replace("\\", "/"),
                        "phan": art["phan"],
                        "chuong": art["chuong"],
                        "muc": art["muc"],
                        "dieu_so": art["dieu_so"],
                        "dieu_tieu_de": art["dieu_tieu_de"],
                        "khoan_so": None,
                        "chunk_level": "dieu",
                        "char_count": len(text),
                        "word_count": len(text.split()),
                    },
                )
            )
        else:
            intro_block = "\n".join(intro_lines).strip()
            for khoan_so, k_lines in khoans:
                khoan_chunks += 1
                k_raw_parts = [art["dieu_header"]]
                if intro_block:
                    k_raw_parts.append(intro_block)
                k_raw_parts.extend(k_lines)
                k_raw = "\n".join(k_raw_parts).strip()
                text = f"{prefix}\n{k_raw}"
                chunks.append(
                    LegalChunk(
                        chunk_id=f"{slug}__dieu_{art['dieu_so']}__khoan_{khoan_so}",
                        text=text,
                        raw_text=k_raw,
                        metadata={
                            "linh_vuc": linh_vuc,
                            "ten_van_ban": ten_van_ban,
                            "so_hieu": so_hieu,
                            "source_file": str(docx_path.relative_to(BASE_DIR)).replace("\\", "/"),
                            "phan": art["phan"],
                            "chuong": art["chuong"],
                            "muc": art["muc"],
                            "dieu_so": art["dieu_so"],
                            "dieu_tieu_de": art["dieu_tieu_de"],
                            "khoan_so": khoan_so,
                            "chunk_level": "khoan",
                            "char_count": len(text),
                            "word_count": len(text.split()),
                        },
                    )
                )

    char_lens = [c.metadata["char_count"] for c in chunks]
    doc_stat = {
        "linh_vuc": linh_vuc,
        "file": docx_path.name,
        "so_hieu": so_hieu,
        "dieu_count": len(articles),
        "chunk_count": len(chunks),
        "dieu_level_chunks": dieu_chunks,
        "khoan_level_chunks": khoan_chunks,
        "min_chars": min(char_lens) if char_lens else 0,
        "median_chars": int(median(char_lens)) if char_lens else 0,
        "max_chars": max(char_lens) if char_lens else 0,
    }
    return chunks, doc_stat


def write_jsonl(chunks: list[LegalChunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunking van ban phap luat theo cau truc Phan -> Chuong -> Muc -> Dieu -> Khoan"
    )
    parser.add_argument(
        "--strategy",
        choices=("hybrid", "khoan", "dieu"),
        default="hybrid",
        help="Chien luoc cat: hybrid (mac dinh: giu Dieu neu <= max-dieu-chars, tach Khoan neu dai), khoan, dieu",
    )
    parser.add_argument(
        "--max-dieu-chars",
        type=int,
        default=1200,
        help="Nguong ky tu de tach 1 Dieu thanh cac Khoan trong che do hybrid (mac dinh: 1200)",
    )
    parser.add_argument("--verbose", action="store_true", help="Bat debug log")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)

    docx_files = sorted(IN_DIR.glob("*/*.docx"))
    if not docx_files:
        logger.error("Khong tim thay file .docx nao trong %s", IN_DIR)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks: list[LegalChunk] = []
    doc_stats: list[dict] = []

    logger.info(
        "Bat dau chunking %d file .docx | strategy=%s | max_dieu_chars=%d",
        len(docx_files),
        args.strategy,
        args.max_dieu_chars,
    )

    for docx_path in docx_files:
        linh_vuc = docx_path.parent.name
        chunks, stat = chunk_docx_file(
            docx_path,
            linh_vuc=linh_vuc,
            strategy=args.strategy,
            max_dieu_chars=args.max_dieu_chars,
        )
        all_chunks.extend(chunks)
        doc_stats.append(stat)

        per_doc_out = OUT_DIR / "per_doc" / linh_vuc / f"{docx_path.stem}.jsonl"
        write_jsonl(chunks, per_doc_out)

        logger.info(
            "[OK] %-42s | Dieu=%3d | Chunks=%4d (dieu=%3d, khoan=%4d) | chars(med=%4d, max=%5d)",
            docx_path.name,
            stat["dieu_count"],
            stat["chunk_count"],
            stat["dieu_level_chunks"],
            stat["khoan_level_chunks"],
            stat["median_chars"],
            stat["max_chars"],
        )

    all_out = OUT_DIR / "all_chunks.jsonl"
    write_jsonl(all_chunks, all_out)

    all_chars = sorted(c.metadata["char_count"] for c in all_chunks)
    p95_idx = int(0.95 * (len(all_chars) - 1)) if all_chars else 0
    summary = {
        "strategy": args.strategy,
        "max_dieu_chars": args.max_dieu_chars,
        "total_documents": len(docx_files),
        "total_dieu": sum(s["dieu_count"] for s in doc_stats),
        "total_chunks": len(all_chunks),
        "total_dieu_level_chunks": sum(s["dieu_level_chunks"] for s in doc_stats),
        "total_khoan_level_chunks": sum(s["khoan_level_chunks"] for s in doc_stats),
        "char_distribution": {
            "min": all_chars[0] if all_chars else 0,
            "median": int(median(all_chars)) if all_chars else 0,
            "p95": all_chars[p95_idx] if all_chars else 0,
            "max": all_chars[-1] if all_chars else 0,
        },
        "documents": doc_stats,
    }
    stats_path = OUT_DIR / "chunk_stats.json"
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "=== HOAN TAT: %d Dieu -> %d chunks | Output: %s | Stats: %s ===",
        summary["total_dieu"],
        summary["total_chunks"],
        all_out,
        stats_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
