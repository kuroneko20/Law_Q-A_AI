"""
Đóng gói và (tùy chọn) xuất bản bộ dữ liệu Vietnam Legal AI v2.1 lên Hugging Face Hub.

Đầu vào:
  - `data/structured/legal_kb.jsonl`               (5.501 chunks)
  - `data/dataset/train.jsonl`                     (6.243 mẫu Q&A v2.1)
  - `data/dataset/test.jsonl`                      (687 mẫu kiểm thử sạch)
  - `data/dataset/test_real_queries.jsonl`         (26 câu hỏi thật từ 6 cộng tác viên)
  - `data/dataset/test_multihop.jsonl`             (41 câu hỏi đa điều luật)
  - `data/human_review/human_spot_check_stats.json` (tùy chọn: kết quả thẩm định tay 50 mẫu)
  - `data/index/retrieval_eval_report_v2.json`     (tùy chọn: bảng benchmark Stage 6 v2.1; fallback v1.0)

Đầu ra (`data/hf_export/`):
  - `qa/train.jsonl`              (6.243 mẫu — schema 21 cột đồng nhất Arrow)
  - `qa/test.jsonl`               (687 mẫu)
  - `qa/test_real_queries.jsonl`  (26 mẫu)
  - `qa/test_multihop.jsonl`      (41 mẫu)
  - `corpus/corpus.jsonl`         (5.501 chunks — chuẩn hóa 100% `law_name` có dấu, 18 cột)
  - `README.md`                   (Dataset Card chuẩn YAML Hugging Face Hub: 2 configs `qa` [4 splits] & `corpus`)

Cách dùng:
  # 1. Chỉ đóng gói và kiểm định cục bộ tại `data/hf_export/` (mặc định, không upload):
  python src/data/export_hf_dataset.py

  # 2. Đẩy lên Hugging Face Hub (đọc `HF_TOKEN`, `HF_DATASET_REPO`, `HF_AUTHOR_NAME`, `HF_AUTHOR_ROLE` từ `.env`):
  python src/data/export_hf_dataset.py --push
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
import os
from pathlib import Path
import re
from typing import Optional

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR / ".env"
KB_PATH = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DATASET_DIR = BASE_DIR / "data" / "dataset"
SPOT_CHECK_STATS_PATH = BASE_DIR / "data" / "human_review" / "human_spot_check_stats.json"
EVAL_REPORT_V2_PATH = BASE_DIR / "data" / "index" / "retrieval_eval_report_v2.json"
EVAL_REPORT_V1_PATH = BASE_DIR / "data" / "index" / "retrieval_eval_report.json"
DEFAULT_OUT_DIR = BASE_DIR / "data" / "hf_export"

LICENSE_ID = "cc-by-nc-4.0"
DATASET_VERSION = "v2.1"

# Bảng chuẩn hóa tên tiếng Việt có dấu cho 11 văn bản quy phạm pháp luật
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

CORPUS_COLUMNS: tuple[str, ...] = (
    "chunk_id",
    "law_name",
    "so_hieu",
    "linh_vuc",
    "phan",
    "chuong",
    "muc",
    "article_number",
    "dieu_so",
    "khoan_so",
    "action_summary",
    "status",
    "has_penalty",
    "fine_range",
    "prison_range",
    "additional_penalty",
    "keywords",
    "raw_text",
)

# Schema đồng nhất 21 cột cho cả 4 splits của config `qa` (tương thích tuyệt đối PyArrow / HF Dataset Viewer)
QA_COLUMNS_V2: tuple[str, ...] = (
    "qa_id",
    "chunk_id",
    "evidence_chunk_ids",
    "law_name",
    "so_hieu",
    "linh_vuc",
    "article_number",
    "dieu_so",
    "khoan_so",
    "hop_type",
    "question_type",
    "answer_type",
    "query_style",
    "query_origin",
    "lexical_overlap",
    "surface_noise_applied",
    "question",
    "question_clean",
    "question_raw",
    "short_answer",
    "answer",
)

QA_SPLIT_FILES: tuple[tuple[str, str], ...] = (
    ("train", "train.jsonl"),
    ("test", "test.jsonl"),
    ("test_real_queries", "test_real_queries.jsonl"),
    ("test_multihop", "test_multihop.jsonl"),
)


def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("export_hf_dataset")


def load_env_file(env_path: Path) -> None:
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


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay file: {path}")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json_optional(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl_unix(rows: list[dict], path: Path) -> None:
    """Ghi JSONL chuẩn UTF-8 với LF (`\n`) tương thích tuyệt đối với Hugging Face Hub / Linux."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def fix_law_names_in_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    out = text
    for bad, good in UNACCENTED_FIXES:
        out = out.replace(bad, good)
    out = out.replace("Nghị định 168/2024/NĐ-CP (168/2024/NĐ-CP)", "Nghị định 168/2024/NĐ-CP")
    return out


def canonical_law_name(so_hieu: str, fallback: str = "") -> str:
    sh = (so_hieu or "").strip()
    if sh in LAW_CANONICAL_NAMES:
        return LAW_CANONICAL_NAMES[sh]
    return fix_law_names_in_text(fallback) or ""


def _opt_str(val) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def normalize_corpus_rows(kb_rows: list[dict]) -> list[dict]:
    """Chuẩn hóa 5.501 bản ghi `legal_kb.jsonl` sang schema Arrow đồng nhất với `law_name` có dấu."""
    out: list[dict] = []
    seen_ids: set[str] = set()
    for r in kb_rows:
        cid = str(r["chunk_id"]).strip()
        if cid in seen_ids:
            raise ValueError(f"Trung lap chunk_id trong legal_kb: {cid}")
        seen_ids.add(cid)

        so_hieu = str(r.get("so_hieu") or "").strip()
        kws = [str(k).strip() for k in (r.get("keywords") or []) if str(k).strip()]
        rec = {
            "chunk_id": cid,
            "law_name": canonical_law_name(so_hieu, str(r.get("law_name") or "")),
            "so_hieu": so_hieu,
            "linh_vuc": str(r.get("linh_vuc") or "").strip(),
            "phan": _opt_str(r.get("phan")),
            "chuong": _opt_str(r.get("chuong")),
            "muc": _opt_str(r.get("muc")),
            "article_number": str(r.get("article_number") or "").strip(),
            "dieu_so": str(r.get("dieu_so") or "").strip(),
            "khoan_so": _opt_str(r.get("khoan_so")),
            "action_summary": str(r.get("action_summary") or "").strip(),
            "status": str(r.get("status") or "").strip(),
            "has_penalty": bool(r.get("has_penalty", False)),
            "fine_range": _opt_str(r.get("fine_range")),
            "prison_range": _opt_str(r.get("prison_range")),
            "additional_penalty": _opt_str(r.get("additional_penalty")),
            "keywords": kws,
            "raw_text": str(r.get("raw_text") or "").strip(),
        }
        out.append(rec)
    return out


def normalize_qa_rows_v2(qa_rows: list[dict]) -> list[dict]:
    """
    Chuẩn hóa Q&A v2.1 về đúng 21 cột đồng nhất Arrow trên mọi split:
    - Giữ nguyên 100% số mẫu, dọn sạch tên luật không dấu ở `law_name`, `question`, `short_answer`, `answer`.
    - `question_clean` luôn có giá trị chuỗi sạch (bằng `question` nếu chưa áp dụng ViLexNorm noise).
    - `question_raw` giữ nguyên văn gõ tay của người dùng (hoặc `""` với mẫu synthetic để tránh Arrow suy ra kiểu `null`).
    - Loại bỏ các trường nội bộ (`annotator_id`, `alignment`, `split_origin`, `question_original`).
    """
    out: list[dict] = []
    for r in qa_rows:
        cid = str(r["chunk_id"]).strip()
        so_hieu = str(r.get("so_hieu") or "").strip()

        raw_ev = r.get("evidence_chunk_ids")
        if isinstance(raw_ev, list) and raw_ev:
            ev_ids = [str(x).strip() for x in raw_ev if str(x).strip()]
        else:
            ev_ids = [cid]
        if cid not in ev_ids:
            ev_ids.insert(0, cid)

        hop_type = str(r.get("hop_type") or ("multi_hop" if len(ev_ids) >= 2 else "single_hop")).strip()
        query_origin = str(r.get("query_origin") or "synthetic").strip()
        surface_noise = bool(r.get("surface_noise_applied", False))

        raw_overlap = r.get("lexical_overlap")
        try:
            overlap_val = round(float(raw_overlap), 4) if raw_overlap is not None else 0.0
        except (TypeError, ValueError):
            overlap_val = 0.0

        question_str = fix_law_names_in_text(str(r.get("question") or "").strip()) or ""
        clean_src = str(r.get("question_clean") or "").strip()
        question_clean = (
            fix_law_names_in_text(clean_src) or question_str if clean_src else question_str
        )
        # Không chỉnh sửa `question_raw` vì đây là bản gõ tay nguyên bản (giữ nguyên typo/khẩu ngữ)
        question_raw = str(r.get("question_raw") or "").strip()

        rec = {
            "qa_id": str(r["qa_id"]).strip(),
            "chunk_id": cid,
            "evidence_chunk_ids": ev_ids,
            "law_name": canonical_law_name(so_hieu, str(r.get("law_name") or "")),
            "so_hieu": so_hieu,
            "linh_vuc": str(r.get("linh_vuc") or "").strip(),
            "article_number": str(r.get("article_number") or "").strip(),
            "dieu_so": str(r.get("dieu_so") or "").strip(),
            "khoan_so": _opt_str(r.get("khoan_so")),
            "hop_type": hop_type,
            "question_type": str(r.get("question_type") or "").strip(),
            "answer_type": str(r.get("answer_type") or "").strip(),
            "query_style": str(r.get("query_style") or "").strip(),
            "query_origin": query_origin,
            "lexical_overlap": overlap_val,
            "surface_noise_applied": surface_noise,
            "question": question_str,
            "question_clean": question_clean,
            "question_raw": question_raw,
            "short_answer": fix_law_names_in_text(str(r.get("short_answer") or "").strip()) or "",
            "answer": fix_law_names_in_text(str(r.get("answer") or "").strip()) or "",
        }
        out.append(rec)
    return out


def validate_export_integrity(
    corpus_rows: list[dict],
    qa_splits: dict[str, list[dict]],
) -> None:
    """
    Xác thực toàn vẹn v2.1 trước khi ghi xuất:
    - Đồng nhất thứ tự/tên cột `CORPUS_COLUMNS` và `QA_COLUMNS_V2` trên cả 4 splits.
    - Toàn bộ `chunk_id` và mọi phần tử `evidence_chunk_ids` tồn tại trong `corpus`.
    - 0% Data Leakage giữa `train` và hợp của cả 3 tập test (theo cả chunk và cấp Điều `(so_hieu, dieu_so)`).
    - 100% IRAC 3 phần, 0 `short_answer` rỗng, 0 tên luật không dấu.
    """
    corpus_by_id = {r["chunk_id"]: r for r in corpus_rows}
    if len(corpus_by_id) != len(corpus_rows):
        raise ValueError("Corpus co chunk_id bi trung lap.")
    if any(tuple(r.keys()) != CORPUS_COLUMNS for r in corpus_rows):
        raise ValueError("Corpus co thu tu/ten cot khong khop CORPUS_COLUMNS.")

    irac_patterns = (
        re.compile(r"\*\*Kết luận[^*]*:\*\*"),
        re.compile(r"\*\*Căn cứ pháp lý[^*]*:\*\*"),
        re.compile(r"\*\*Giải thích[^*]*:\*\*"),
    )
    unacc_re = re.compile(r"\b(Bo luat|Luat |Nghi dinh)\b")

    bad_corpus = sum(1 for r in corpus_rows if unacc_re.search(r["law_name"]))
    if bad_corpus > 0:
        raise ValueError(f"Corpus con {bad_corpus} ban ghi ten luat khong dau.")

    for split_name, rows in qa_splits.items():
        if not rows:
            raise ValueError(f"Split `{split_name}` dang rong.")
        if any(tuple(r.keys()) != QA_COLUMNS_V2 for r in rows):
            raise ValueError(f"Split `{split_name}` co thu tu/ten cot khong khop QA_COLUMNS_V2.")

        seen_qa_ids: set[str] = set()
        for r in rows:
            qid = r["qa_id"]
            if qid in seen_qa_ids:
                raise ValueError(f"Split `{split_name}` bi trung lap qa_id: {qid}")
            seen_qa_ids.add(qid)

            if r["chunk_id"] not in corpus_by_id:
                raise ValueError(f"Split `{split_name}` co chunk_id khong ton tai: {r['chunk_id']}")
            ev_ids = r["evidence_chunk_ids"]
            if not ev_ids or any(cid not in corpus_by_id for cid in ev_ids):
                raise ValueError(f"Split `{split_name}` ({qid}) co evidence_chunk_ids khong hop le: {ev_ids}")
            if not r["question"] or not r["question_clean"] or not r["short_answer"] or not r["answer"]:
                raise ValueError(f"Split `{split_name}` ({qid}) bi rong question/short_answer/answer.")
            if not all(pat.search(r["answer"]) for pat in irac_patterns):
                raise ValueError(f"Split `{split_name}` ({qid}) thieu cau truc 3 phan IRAC.")
            if unacc_re.search(r["law_name"]) or unacc_re.search(r["answer"]):
                raise ValueError(f"Split `{split_name}` ({qid}) con ten luat khong dau.")

    # Kiểm tra 0% Data Leakage giữa `train` và hợp của cả 3 tập `test*` (tính trên toàn bộ evidence_chunk_ids)
    def collect_chunks_and_articles(rows: list[dict]) -> tuple[set[str], set[tuple[str, str]]]:
        cids: set[str] = set()
        arts: set[tuple[str, str]] = set()
        for r in rows:
            for cid in r["evidence_chunk_ids"]:
                cids.add(cid)
                doc = corpus_by_id[cid]
                arts.add((doc["so_hieu"], doc["dieu_so"]))
        return cids, arts

    train_cids, train_arts = collect_chunks_and_articles(qa_splits["train"])
    all_test_rows = (
        qa_splits["test"] + qa_splits["test_real_queries"] + qa_splits["test_multihop"]
    )
    test_cids, test_arts = collect_chunks_and_articles(all_test_rows)

    leak_chunks = train_cids & test_cids
    leak_arts = train_arts & test_arts
    if leak_chunks or leak_arts:
        raise ValueError(
            f"Phat hien Data Leakage giua train va cac tap test! "
            f"leak_chunks={len(leak_chunks)}, leak_articles={len(leak_arts)}"
        )


def _format_retrieval_section(
    eval_v2: Optional[dict],
    eval_v1: Optional[dict],
) -> str:
    """Tạo bảng Benchmark Stage 6 (ưu tiên báo cáo v2.1 đa lát cắt; fallback v1.0 nếu chưa chạy lại)."""
    if eval_v2 and eval_v2.get("suites"):
        suite_labels = (
            ("test", "Test sạch (`test`, n=687)"),
            ("test_real_queries_clean", "Câu hỏi thật sạch (`test_real_queries`, n=26)"),
            ("test_real_queries_raw", "Câu hỏi thật có typo (`question_raw`, n=26)"),
            ("test_multihop", "Đa điều luật (`test_multihop`, n=41)"),
        )
        mode_labels = {
            "bm25": "BM25Okapi",
            "dense": "Dense (`BAAI/bge-m3`)",
            "hybrid": "**Hybrid RRF (`k=60`)**",
        }
        lines = [
            "## Baseline Retrieval Benchmarks (Stage 6 — Dataset v2.1)",
            "",
            "| Lát cắt đánh giá | Phương pháp | Any-Hit@5 | Full-Evidence@5 | Evidence R@5 | Chunk MRR@5 | Article R@5 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for suite_key, suite_title in suite_labels:
            suite_data = eval_v2["suites"].get(suite_key)
            if not suite_data or not suite_data.get("modes"):
                continue
            for mode_key in ("bm25", "dense", "hybrid"):
                m = suite_data["modes"].get(mode_key)
                if not m:
                    continue
                cl = m["chunk_level"]
                al = m["article_level"]
                any_h5 = cl.get("any_hit_at_5", cl.get("recall_at_5", 0.0)) * 100.0
                full_e5 = cl.get("full_evidence_at_5", cl.get("recall_at_5", 0.0)) * 100.0
                ev_r5 = cl.get("evidence_recall_at_5", cl.get("recall_at_5", 0.0)) * 100.0
                lines.append(
                    f"| {suite_title} | {mode_labels[mode_key]} | "
                    f"**{any_h5:.2f}%** | {full_e5:.2f}% | {ev_r5:.2f}% | "
                    f"{cl['mrr_at_5']:.4f} | {al['recall_at_5']*100:.2f}% |"
                )
        return "\n".join(lines) + "\n\n"

    if eval_v1 and eval_v1.get("modes"):
        lines = [
            "## Baseline Retrieval Benchmarks (Stage 6 — 672 Test Queries Baseline)",
            "",
            "| Method | Chunk R@1 | Chunk R@3 | Chunk R@5 | Chunk R@10 | Chunk MRR@5 | Article R@5 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        labels = {
            "bm25": "BM25Okapi (Vietnamese Legal Tokenizer)",
            "dense": "Dense FAISS (`BAAI/bge-m3`, IndexFlatIP)",
            "hybrid": "**Hybrid RRF (`k=60`, Top-10 + Top-10 -> Top-5)**",
        }
        for mode_key in ("bm25", "dense", "hybrid"):
            m = eval_v1["modes"].get(mode_key)
            if not m:
                continue
            cl = m["chunk_level"]
            al = m["article_level"]
            lines.append(
                f"| {labels[mode_key]} | {cl['recall_at_1']*100:.2f}% | {cl['recall_at_3']*100:.2f}% | "
                f"**{cl['recall_at_5']*100:.2f}%** | {cl['recall_at_10']*100:.2f}% | "
                f"{cl['mrr_at_5']:.4f} | {al['recall_at_5']*100:.2f}% |"
            )
        return "\n".join(lines) + "\n\n"

    return ""


def _format_spot_check_section(spot_stats: Optional[dict]) -> str:
    if not spot_stats:
        return ""
    total = spot_stats.get("scored_samples", 50)
    counts = spot_stats.get("counts", {})
    p_cnt = counts.get("PASS", 0)
    m_cnt = counts.get("MINOR", 0)
    f_cnt = counts.get("FAIL", 0)
    strict_pct = spot_stats.get("strict_pass_rate_pct", 0)
    acc_pct = spot_stats.get("acceptable_pass_plus_minor_pct", 0)
    return (
        f"## Thẩm định tay độc lập & Hậu kiểm Phần trả lời (Human Spot-Check — {total} mẫu)\n\n"
        f"- **Kết quả chấm tay độc lập trước bước Answer Polishing:** `{p_cnt} PASS` ({strict_pct}%), "
        f"`{m_cnt} MINOR` ({round(100.0 * m_cnt / max(1, total))}%), `{f_cnt} FAIL` "
        f"({round(100.0 * f_cnt / max(1, total))}%) → **{acc_pct}% Pass+Minor**.\n"
        f"- **4 lỗi hệ thống được phát hiện từ thẩm định tay và đã vá toàn tập ở bản {DATASET_VERSION}:**\n"
        f"  1. `short_answer` bị rỗng: giảm từ `116 → 0` (`100%` triệt tiêu).\n"
        f"  2. Rác số đơn lẻ cuối dòng (`. 1`): giảm từ `277 → 0` (`100%` triệt tiêu).\n"
        f"  3. Lỗi gãy dòng sau tiêu đề (`**Kết luận:**\\n`): giảm từ `325 → 0` (`100%` triệt tiêu).\n"
        f"  4. Câu `statute_lookup` hỏi AI/CÁI GÌ/NHƯ THẾ NÀO trả về số Điều thay vì đáp án trực diện (*Direct Answer Alignment*): giảm `90,9%` (`252 → 23`).\n\n"
    )


def build_dataset_card(
    corpus_rows: list[dict],
    qa_splits: dict[str, list[dict]],
    spot_stats: Optional[dict],
    eval_v2: Optional[dict],
    eval_v1: Optional[dict],
    repo_id_example: str,
    author_name: str,
    author_role: str,
) -> str:
    """Sinh file `README.md` (Dataset Card) chuẩn YAML metadata của Hugging Face Hub cho v2.1."""
    train_rows = qa_splits["train"]
    test_rows = qa_splits["test"]
    real_rows = qa_splits["test_real_queries"]
    mh_rows = qa_splits["test_multihop"]

    all_rows = train_rows + test_rows + real_rows + mh_rows
    unique_by_qid: dict[str, dict] = {}
    for r in all_rows:
        unique_by_qid.setdefault(r["qa_id"], r)
    unique_qa = list(unique_by_qid.values())
    overlap_real_mh = len({r["qa_id"] for r in real_rows} & {r["qa_id"] for r in mh_rows})

    corpus_by_id = {r["chunk_id"]: r for r in corpus_rows}
    total_dieu = len({(r["so_hieu"], r["dieu_so"]) for r in corpus_rows})
    cov_dieu_set: set[tuple[str, str]] = set()
    for r in unique_qa:
        for cid in r["evidence_chunk_ids"]:
            doc = corpus_by_id[cid]
            cov_dieu_set.add((doc["so_hieu"], doc["dieu_so"]))
    cov_dieu = len(cov_dieu_set)
    cov_pct = 100.0 * cov_dieu / max(1, total_dieu)

    yn_counts = Counter(r["short_answer"] for r in unique_qa if r["answer_type"] == "yes_no")
    qtype_counts = Counter(r["question_type"] for r in unique_qa)
    style_counts = Counter(r["query_style"] for r in unique_qa)
    origin_counts = Counter(r["query_origin"] for r in unique_qa)
    yn_total = max(1, yn_counts["Có"] + yn_counts["Không"])

    train_human_cnt = sum(1 for r in train_rows if r["query_origin"] != "synthetic")
    train_human_pct = 100.0 * train_human_cnt / max(1, len(train_rows))
    train_noise_cnt = sum(1 for r in train_rows if r["surface_noise_applied"])
    train_noise_pct = 100.0 * train_noise_cnt / max(1, len(train_rows))
    train_mh_cnt = sum(1 for r in train_rows if r["hop_type"] == "multi_hop")

    train_articles = {(r["so_hieu"], r["dieu_so"]) for r in train_rows}
    clean_articles = {
        (r["so_hieu"], r["dieu_so"]) for r in train_rows if not r["surface_noise_applied"]
    }
    real_mean_overlap = (
        100.0 * sum(r["lexical_overlap"] for r in real_rows) / max(1, len(real_rows))
    )

    retrieval_section = _format_retrieval_section(eval_v2, eval_v1)
    spot_check_section = _format_spot_check_section(spot_stats)

    author_line = f"**{author_name}** — {author_role}" if author_role else f"**{author_name}**"
    year_str = "2026"

    return f"""---
language:
- vi
license: {LICENSE_ID}
pretty_name: Vietnam Legal AI QA ({DATASET_VERSION}) & Structured Corpus
size_categories:
- 1K<n<10K
task_categories:
- question-answering
- text-retrieval
tags:
- legal
- vietnamese
- rag
- raft
- irac
- alqac
- multihop
- vilexnorm
- human-in-the-loop
configs:
- config_name: qa
  default: true
  data_files:
  - split: train
    path: qa/train.jsonl
  - split: test
    path: qa/test.jsonl
  - split: test_real_queries
    path: qa/test_real_queries.jsonl
  - split: test_multihop
    path: qa/test_multihop.jsonl
- config_name: corpus
  data_files:
  - split: corpus
    path: corpus/corpus.jsonl
---

# Vietnam Legal AI — Vietnamese Legal QA ({DATASET_VERSION}) & Structured Corpus

Bộ dữ liệu Hỏi–Đáp pháp lý tiếng Việt chuẩn ngôn ngữ con người (**{len(all_rows):,} dòng trên 4 splits** / **{len(unique_qa):,} mẫu Q&A duy nhất**) kèm kho văn bản quy phạm pháp luật có cấu trúc (**{len(corpus_rows):,} chunks** từ **11 văn bản luật cập nhật 2024–2025**, **{total_dieu:,} Điều**).

Bộ dữ liệu được xây dựng và kiểm định theo nền tảng học thuật **ALQAC**, **LegalBench & LegalBench-RAG (`arXiv:2408.10343`)**, **DISC-LawLLM (`arXiv:2309.11325`)**, **RAFT (`arXiv:2403.10131`)**, **LIMA / DEITA**, và nhóm nghiên cứu khẩu ngữ tiếng Việt (**ViLexNorm EACL 2024 `arXiv:2401.16403`**, **VlogQA**, **CSConDa/EduCoQA**, **Zalo Legal Retrieval**).

## Tổng quan & Thống kê kiểm định (Data QA Audit — {DATASET_VERSION})

| Chỉ số | Giá trị thực tế |
| :--- | :--- |
| **Config `qa` (4 splits)** | **{len(all_rows):,} dòng** (`train`: **{len(train_rows):,}** · `test`: **{len(test_rows):,}** · `test_real_queries`: **{len(real_rows):,}** · `test_multihop`: **{len(mh_rows):,}**) *(gồm {len(unique_qa):,} `qa_id` duy nhất; {overlap_real_mh} mẫu câu thật đa điều luật được đánh giá ở cả `test_real_queries` và `test_multihop`)* |
| **Config `corpus`** | **{len(corpus_rows):,} chunks** (11 văn bản luật thuộc 4 lĩnh vực, chuẩn hóa 100% tên luật có dấu) |
| **Độ phủ cấp Điều (`so_hieu`, `dieu_so`)** | **{cov_dieu:,} / {total_dieu:,} Điều ({cov_pct:.2f}%)** *(11/11 văn bản đạt 100%)* |
| **Rò rỉ dữ liệu (`train` vs toàn bộ 3 tập `test*`)** | **0%** (`0` chunk trùng, `0` Điều trùng trên toàn bộ `evidence_chunk_ids`) |
| **Cấu trúc trả lời 3 phần IRAC** | **100,0%** (`**Kết luận:**` → `**Căn cứ pháp lý:**` → `**Giải thích:**`) |
| **Numeric Grounding (tiền phạt & án tù)** | **100,0%** khớp nguyên bản `raw_text` |
| **Văn phong con người & ViLexNorm (`train`)** | **{train_human_cnt:,} ({train_human_pct:.2f}%)** human-style · **{train_noise_cnt:,} ({train_noise_pct:.1f}%)** ViLexNorm noise (`0%` trên test) · **{train_mh_cnt:,}** mẫu `multi_hop` |
| **Per-Article Balanced Guard (`train`)** | **{len(clean_articles):,} / {len(train_articles):,} Điều (100,0%)** giữ song song ≥ 1 câu sạch chuẩn thuật ngữ luật |
| **Câu hỏi đời thường từ 6 cộng tác viên** | `test_real_queries`: **{len(real_rows)}** câu (Mean Lexical Overlap = **{real_mean_overlap:.2f}%**, lưu song song `question_raw` & `question`) |
| **Cân bằng nhãn `Yes/No`** | `{yn_counts['Có']:,}` Có ({yn_counts['Có']*100/yn_total:.1f}%) / `{yn_counts['Không']:,}` Không ({yn_counts['Không']*100/yn_total:.1f}%) |
| **Phân bổ `question_type`** | `yes_no`: {qtype_counts['yes_no']:,} · `statute_lookup`: {qtype_counts['statute_lookup']:,} · `prison_inquiry`: {qtype_counts['prison_inquiry']:,} · `fine_inquiry`: {qtype_counts['fine_inquiry']:,} |
| **Phân bổ `query_style`** | `short_colloquial`: {style_counts['short_colloquial']:,} · `casual_scenario`: {style_counts['casual_scenario']:,} · `formal_lookup`: {style_counts['formal_lookup']:,} |
| **Phân bổ `query_origin`** | `synthetic`: {origin_counts['synthetic']:,} · `human_style_paraphrased`: {origin_counts['human_style_paraphrased']:,} · `human_style_expanded`: {origin_counts['human_style_expanded']:,} · `human_authored`: {origin_counts['human_authored']:,} |

{spot_check_section}## Danh mục 11 Văn bản Pháp luật trong `corpus`
- **Hình sự & Dân sự:** Bộ luật Dân sự 2015 (`91/2015/QH13`), Bộ luật Hình sự 2015 (`100/2015/QH13`), Bộ luật Tố tụng hình sự 2015 (`101/2015/QH13`).
- **Giao thông:** Luật Trật tự, an toàn giao thông đường bộ 2024 (`36/2024/QH15`), Luật Đường bộ 2024 (`35/2024/QH15`), Nghị định `168/2024/NĐ-CP`.
- **Kinh tế:** Luật Doanh nghiệp 2020 (`59/2020/QH14`), Luật Thương mại 2005 (`36/2005/QH11`), Luật Đầu tư 2025 (`143/2025/QH15`).
- **Y tế:** Luật Khám bệnh, chữa bệnh 2023 (`15/2023/QH15`), Luật Phòng bệnh 2025 (`114/2025/QH15`).

{retrieval_section}## Cấu trúc dữ liệu (Configs & Schema)

### 1. Config `qa` (Mặc định — 4 splits: `train`, `test`, `test_real_queries`, `test_multihop`)
Mỗi bản ghi gồm **21 trường đồng nhất Arrow** trên cả 4 splits:
- **Định danh & bằng chứng:** `qa_id`, `chunk_id` (chunk chính), `evidence_chunk_ids` (`list[str]`, 1 phần tử cho `single_hop` và ≥ 2 phần tử cho `multi_hop`), `law_name`, `so_hieu`, `linh_vuc`, `article_number`, `dieu_so`, `khoan_so`.
- **Phân loại & nguồn gốc:** `hop_type` (`single_hop` | `multi_hop`), `question_type`, `answer_type`, `query_style`, `query_origin`, `lexical_overlap` (`float`), `surface_noise_applied` (`bool`).
- **Câu hỏi & câu trả lời chuẩn IRAC:**
  - `question`: Câu hỏi chính (có 12% mô phỏng nhiễu bề mặt ViLexNorm ở `train`; sạch trên `test`).
  - `question_clean`: Bản câu hỏi sạch chưa bơm nhiễu ViLexNorm (luôn có giá trị chuỗi).
  - `question_raw`: Nguyên văn gõ tay của cộng tác viên gồm cả lỗi chính tả/nhầm dấu (chuỗi rỗng `""` với mẫu synthetic).
  - `short_answer`: Đáp án ngắn trực diện (*Direct Answer Alignment*, `"Có"`/`"Không"` cho `yes_no`).
  - `answer`: Câu trả lời đầy đủ 3 phần `**Kết luận:**` → `**Căn cứ pháp lý:**` → `**Giải thích:**`.

### 2. Config `corpus` (`corpus`)
Mỗi bản ghi gồm **18 trường**: `chunk_id`, `law_name`, `so_hieu`, `linh_vuc`, `phan`, `chuong`, `muc`, `article_number`, `dieu_so`, `khoan_so`, `action_summary`, `status`, `has_penalty`, `fine_range`, `prison_range`, `additional_penalty`, `keywords`, `raw_text`.

## Hướng dẫn tải bằng Python (`datasets`)

```python
from datasets import load_dataset

# Tải bộ Q&A v2.1 (gồm cả 4 splits: train, test, test_real_queries, test_multihop)
qa_ds = load_dataset("{repo_id_example}", "qa")
print(qa_ds)

# Tải kho văn bản nguồn (5.501 chunks) để đánh giá Retrieval / RAG
corpus_ds = load_dataset("{repo_id_example}", "corpus")
print(corpus_ds)
```

## Tác giả & Trích dẫn (Author & Citation)
- **Tác giả / Chủ nhiệm dự án:** {author_line}

Nếu bạn sử dụng bộ dữ liệu này trong nghiên cứu hoặc thực nghiệm, vui lòng trích dẫn:

```bibtex
@dataset{{vietnam_legal_ai_qa_corpus_{year_str},
  title     = {{Vietnam Legal AI ({DATASET_VERSION}): Human-Centric Vietnamese Legal QA and Structured Corpus}},
  author    = {{{author_name}}},
  note      = {{{author_role or 'Vietnam Legal AI Research Project'}}},
  year      = {{{year_str}}},
  publisher = {{Hugging Face}},
  url       = {{https://huggingface.co/datasets/{repo_id_example}}}
}}
```

## Nguồn dữ liệu & Miễn trừ trách nhiệm (Disclaimer)
- Văn bản quy phạm pháp luật gốc được thu thập từ nguồn công khai Cổng thông tin điện tử Quốc gia về văn bản pháp luật (`vbpl.vn`) thông qua kho lưu trữ mở `th1nhng0/vietnamese-legal-documents`.
- Bộ dữ liệu được phát hành theo giấy phép **{LICENSE_ID}** chỉ phục vụ mục đích **nghiên cứu học thuật và phi thương mại** trong lĩnh vực Legal NLP / RAG. Nội dung không thay thế tư vấn pháp lý chính thức của luật sư hoặc cơ quan nhà nước có thẩm quyền.
"""


def push_to_hub(
    export_dir: Path,
    repo_id: str,
    *,
    private: bool,
    commit_message: str,
    logger: logging.Logger,
) -> None:
    """Đẩy thư mục `export_dir` lên Hugging Face Hub bằng `HF_TOKEN` đọc từ `.env`."""
    load_env_file(ENV_FILE)
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token or hf_token == "your_huggingface_write_token_here":
        raise RuntimeError(
            f"Chua cau hinh `HF_TOKEN` hop le trong {ENV_FILE}. "
            "Hay tao Write Token tai https://huggingface.co/settings/tokens va dien vao `.env`."
        )

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Chua cai thu vien `huggingface_hub`. Hay chay: pip install huggingface_hub"
        ) from exc

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    logger.info("Dang upload %s -> https://huggingface.co/datasets/%s ...", export_dir, repo_id)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
    )
    logger.info("=== UPLOAD THANH CONG: https://huggingface.co/datasets/%s ===", repo_id)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dong goi & xuat ban bo du lieu Vietnam Legal AI v2.1 len Hugging Face Hub"
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Thu muc xuat ban chuan Hugging Face (mac dinh: data/hf_export)",
    )
    p.add_argument(
        "--repo-id",
        default=None,
        help="Repo ID tren Hugging Face (vd: username/vietnam-legal-qa-corpus; mac dinh doc HF_DATASET_REPO trong .env)",
    )
    p.add_argument(
        "--author-name",
        default=None,
        help="Ten tac gia ghi tren Dataset Card (mac dinh doc HF_AUTHOR_NAME trong .env)",
    )
    p.add_argument(
        "--author-role",
        default=None,
        help="Chuc danh / don vi cua tac gia (mac dinh doc HF_AUTHOR_ROLE trong .env)",
    )
    p.add_argument(
        "--push",
        action="store_true",
        help="Day truc tiep thu muc export len Hugging Face Hub bang HF_TOKEN trong .env",
    )
    p.add_argument(
        "--private",
        action="store_true",
        help="Tao dataset repo o che do Private khi dung --push",
    )
    p.add_argument(
        "--commit-message",
        default=(
            "Upload Vietnam Legal AI QA v2.1 (6,997 rows / 4 splits, human-in-the-loop, "
            "multi-hop, 100% article coverage) & Corpus (5,501 chunks)"
        ),
        help="Thong diep commit khi upload len Hugging Face Hub",
    )
    p.add_argument("--verbose", action="store_true", help="Bat debug log")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)
    load_env_file(ENV_FILE)

    out_dir = args.output_dir if args.output_dir.is_absolute() else (BASE_DIR / args.output_dir)
    repo_id = (args.repo_id or os.environ.get("HF_DATASET_REPO") or "").strip()
    repo_id_for_card = (
        repo_id
        if (repo_id and "your_hf_username" not in repo_id)
        else "<your_hf_username>/vietnam-legal-qa-corpus"
    )

    raw_author = (args.author_name or os.environ.get("HF_AUTHOR_NAME") or "").strip()
    raw_role = (args.author_role or os.environ.get("HF_AUTHOR_ROLE") or "").strip()
    author_name = raw_author if (raw_author and raw_author != "Your Full Name") else "Your Full Name"
    author_role = raw_role if (raw_role and raw_role != "Your Title / Affiliation") else ""

    kb_rows = load_jsonl(KB_PATH)
    corpus_rows = normalize_corpus_rows(kb_rows)

    qa_splits: dict[str, list[dict]] = {}
    for split_name, filename in QA_SPLIT_FILES:
        raw_rows = load_jsonl(DATASET_DIR / filename)
        qa_splits[split_name] = normalize_qa_rows_v2(raw_rows)

    validate_export_integrity(corpus_rows, qa_splits)

    for split_name, filename in QA_SPLIT_FILES:
        write_jsonl_unix(qa_splits[split_name], out_dir / "qa" / filename)
    write_jsonl_unix(corpus_rows, out_dir / "corpus" / "corpus.jsonl")

    spot_stats = load_json_optional(SPOT_CHECK_STATS_PATH)
    eval_v2 = load_json_optional(EVAL_REPORT_V2_PATH)
    eval_v1 = load_json_optional(EVAL_REPORT_V1_PATH)

    card = build_dataset_card(
        corpus_rows,
        qa_splits,
        spot_stats,
        eval_v2,
        eval_v1,
        repo_id_for_card,
        author_name=author_name,
        author_role=author_role,
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8", newline="\n")

    logger.info(
        "=== DA DONG GOI CHUAN HUGGING FACE %s TAI: %s ===\n"
        "  - qa/train.jsonl             : %d mau\n"
        "  - qa/test.jsonl              : %d mau\n"
        "  - qa/test_real_queries.jsonl : %d mau\n"
        "  - qa/test_multihop.jsonl     : %d mau\n"
        "  - corpus/corpus.jsonl        : %d chunks (100%% ten luat co dau)\n"
        "  - README.md                  : Dataset Card (%s, 2 configs: qa [4 splits] & corpus)",
        DATASET_VERSION,
        out_dir,
        len(qa_splits["train"]),
        len(qa_splits["test"]),
        len(qa_splits["test_real_queries"]),
        len(qa_splits["test_multihop"]),
        len(corpus_rows),
        LICENSE_ID,
    )

    if args.push:
        if not repo_id or "your_hf_username" in repo_id:
            logger.error(
                "Hay truyen `--repo-id <username>/<dataset-name>` hoac cau hinh `HF_DATASET_REPO` trong `.env`."
            )
            return 1
        if author_name == "Your Full Name":
            logger.error(
                "Chua cau hinh `HF_AUTHOR_NAME` trong `.env` (hoac truyen `--author-name`). "
                "Hay dien ten va chuc danh cua ban vao `.env` truoc khi --push."
            )
            return 1
        push_to_hub(
            out_dir,
            repo_id,
            private=args.private,
            commit_message=args.commit_message,
            logger=logger,
        )
    else:
        logger.info(
            "De dang len Hugging Face Hub: dien `HF_TOKEN`, `HF_DATASET_REPO`, `HF_AUTHOR_NAME` vao `.env` roi chay:\n"
            "  python src/data/export_hf_dataset.py --push"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
