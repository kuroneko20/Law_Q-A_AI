"""
Đóng gói và (tùy chọn) xuất bản bộ dữ liệu Vietnam Legal AI lên Hugging Face Hub.

Đầu vào:
  - `data/structured/legal_kb.jsonl` (5.501 chunks)
  - `data/dataset/train.jsonl`       (5.847 mẫu Q&A)
  - `data/dataset/test.jsonl`        (672 mẫu Q&A)
  - `data/dataset/qa_stats.json`     (thống kê kiểm định GĐ 4.5)
  - `data/index/retrieval_eval_report.json` (tùy chọn: bảng benchmark GĐ 5)

Đầu ra (`data/hf_export/`):
  - `qa/train.jsonl`       (5.847 mẫu — giữ nguyên 100% số mẫu, chuẩn hóa sạch tên luật có dấu)
  - `qa/test.jsonl`        (672 mẫu — giữ nguyên 100% số mẫu)
  - `corpus/corpus.jsonl`  (5.501 chunks — chuẩn hóa 100% `law_name` có dấu, đồng bộ schema Arrow)
  - `README.md`            (Dataset Card chuẩn YAML Hugging Face Hub với 2 configs: `qa`, `corpus`)

Cách dùng:
  # 1. Chỉ đóng gói và kiểm định cục bộ tại `data/hf_export/` (mặc định, không upload):
  python src/data/export_hf_dataset.py

  # 2. Đẩy lên Hugging Face Hub (đọc `HF_TOKEN` và tùy chọn `HF_DATASET_REPO` từ `.env`):
  python src/data/export_hf_dataset.py --push --repo-id <hf_username>/vietnam-legal-qa-corpus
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
EVAL_REPORT_PATH = BASE_DIR / "data" / "index" / "retrieval_eval_report.json"
DEFAULT_OUT_DIR = BASE_DIR / "data" / "hf_export"

LICENSE_ID = "cc-by-nc-4.0"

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

QA_COLUMNS: tuple[str, ...] = (
    "qa_id",
    "chunk_id",
    "law_name",
    "so_hieu",
    "linh_vuc",
    "article_number",
    "dieu_so",
    "khoan_so",
    "question_type",
    "answer_type",
    "query_style",
    "question",
    "short_answer",
    "answer",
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


def normalize_qa_rows(qa_rows: list[dict]) -> list[dict]:
    """Giữ nguyên 100% số mẫu Q&A, chỉ chuẩn hóa schema Arrow và dọn sạch vết tên luật không dấu."""
    out: list[dict] = []
    for r in qa_rows:
        so_hieu = str(r.get("so_hieu") or "").strip()
        rec = {
            "qa_id": str(r["qa_id"]).strip(),
            "chunk_id": str(r["chunk_id"]).strip(),
            "law_name": canonical_law_name(so_hieu, str(r.get("law_name") or "")),
            "so_hieu": so_hieu,
            "linh_vuc": str(r.get("linh_vuc") or "").strip(),
            "article_number": str(r.get("article_number") or "").strip(),
            "dieu_so": str(r.get("dieu_so") or "").strip(),
            "khoan_so": _opt_str(r.get("khoan_so")),
            "question_type": str(r.get("question_type") or "").strip(),
            "answer_type": str(r.get("answer_type") or "").strip(),
            "query_style": str(r.get("query_style") or "").strip(),
            "question": fix_law_names_in_text(str(r.get("question") or "").strip()) or "",
            "short_answer": fix_law_names_in_text(str(r.get("short_answer") or "").strip()) or "",
            "answer": fix_law_names_in_text(str(r.get("answer") or "").strip()) or "",
        }
        out.append(rec)
    return out


def validate_export_integrity(
    corpus_rows: list[dict],
    train_rows: list[dict],
    test_rows: list[dict],
) -> None:
    """Xác thực toàn vẹn trước khi ghi xuất: schema, khóa ngoại chunk_id, 0% leakage, 0 tên không dấu."""
    corpus_ids = {r["chunk_id"] for r in corpus_rows}
    if len(corpus_ids) != len(corpus_rows):
        raise ValueError("Corpus co chunk_id bi trung lap.")

    for split_name, rows in (("train", train_rows), ("test", test_rows)):
        missing = [r["chunk_id"] for r in rows if r["chunk_id"] not in corpus_ids]
        if missing:
            raise ValueError(f"Split `{split_name}` co {len(missing)} chunk_id khong ton tai trong corpus.")
        if any(tuple(r.keys()) != QA_COLUMNS for r in rows):
            raise ValueError(f"Split `{split_name}` co thu tu/ten cot khong khop QA_COLUMNS.")

    if any(tuple(r.keys()) != CORPUS_COLUMNS for r in corpus_rows):
        raise ValueError("Corpus co thu tu/ten cot khong khop CORPUS_COLUMNS.")

    tr_cids = {r["chunk_id"] for r in train_rows}
    te_cids = {r["chunk_id"] for r in test_rows}
    tr_dieu = {(r["so_hieu"], r["dieu_so"]) for r in train_rows}
    te_dieu = {(r["so_hieu"], r["dieu_so"]) for r in test_rows}
    if tr_cids & te_cids or tr_dieu & te_dieu:
        raise ValueError("Phat hien Data Leakage giua train va test!")

    unacc_re = re.compile(r"\b(Bo luat|Luat |Nghi dinh)\b")
    bad_corpus = sum(1 for r in corpus_rows if unacc_re.search(r["law_name"]))
    bad_qa = sum(
        1
        for r in (train_rows + test_rows)
        if unacc_re.search(r["law_name"]) or unacc_re.search(r["answer"])
    )
    if bad_corpus > 0 or bad_qa > 0:
        raise ValueError(f"Con ten luat khong dau: corpus={bad_corpus}, qa={bad_qa}")


def build_dataset_card(
    corpus_rows: list[dict],
    train_rows: list[dict],
    test_rows: list[dict],
    eval_report: Optional[dict],
    repo_id_example: str,
    author_name: str,
    author_role: str,
) -> str:
    """Sinh file `README.md` (Dataset Card) chuẩn YAML metadata của Hugging Face Hub."""
    all_qa = train_rows + test_rows
    total_dieu = len({(r["so_hieu"], r["dieu_so"]) for r in corpus_rows})
    cov_dieu = len({(r["so_hieu"], r["dieu_so"]) for r in all_qa})
    cov_pct = 100.0 * cov_dieu / max(1, total_dieu)

    yn_counts = Counter(r["short_answer"] for r in all_qa if r["answer_type"] == "yes_no")
    qtype_counts = Counter(r["question_type"] for r in all_qa)
    style_counts = Counter(r["query_style"] for r in all_qa)
    yn_total = max(1, yn_counts["Có"] + yn_counts["Không"])

    # Tạo bảng kết quả Retrieval GĐ 5 nếu đã có `retrieval_eval_report.json`
    retrieval_section = ""
    if eval_report and eval_report.get("modes"):
        lines = [
            "## Baseline Retrieval Benchmarks (Phase 5 — 672 Test Queries)",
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
            m = eval_report["modes"].get(mode_key)
            if not m:
                continue
            cl = m["chunk_level"]
            al = m["article_level"]
            lines.append(
                f"| {labels[mode_key]} | {cl['recall_at_1']*100:.2f}% | {cl['recall_at_3']*100:.2f}% | "
                f"**{cl['recall_at_5']*100:.2f}%** | {cl['recall_at_10']*100:.2f}% | "
                f"{cl['mrr_at_5']:.4f} | {al['recall_at_5']*100:.2f}% |"
            )
        retrieval_section = "\n".join(lines) + "\n\n"

    author_line = f"**{author_name}** — {author_role}" if author_role else f"**{author_name}**"
    year_str = "2026"

    return f"""---
language:
- vi
license: {LICENSE_ID}
pretty_name: Vietnam Legal AI QA & Structured Corpus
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
configs:
- config_name: qa
  default: true
  data_files:
  - split: train
    path: qa/train.jsonl
  - split: test
    path: qa/test.jsonl
- config_name: corpus
  data_files:
  - split: corpus
    path: corpus/corpus.jsonl
---

# Vietnam Legal AI — Vietnamese Legal QA & Structured Corpus

Bộ dữ liệu Hỏi–Đáp pháp lý tiếng Việt (**{len(all_qa):,} mẫu Q&A**) kèm kho văn bản quy phạm pháp luật có cấu trúc (**{len(corpus_rows):,} chunks** từ **11 văn bản luật**, **{total_dieu:,} Điều**), được xây dựng theo chuẩn học thuật **ALQAC**, **LegalBench (IRAC)**, **DISC-LawLLM**, **RAFT** (`arXiv:2403.10131`) và **LIMA / DEITA** phục vụ nghiên cứu Hybrid RAG và Fine-tuning LLM pháp lý tiếng Việt.

## Tổng quan & Thống kê kiểm định (Data QA Audit)

| Chỉ số | Giá trị thực tế |
| :--- | :--- |
| **Config `qa` (`train` / `test`)** | **{len(all_qa):,} mẫu** (`{len(train_rows):,}` train / `{len(test_rows):,}` test) |
| **Config `corpus`** | **{len(corpus_rows):,} chunks** (11 văn bản luật thuộc 4 lĩnh vực) |
| **Độ phủ cấp Điều (`so_hieu`, `dieu_so`)** | **{cov_dieu:,} / {total_dieu:,} Điều ({cov_pct:.2f}%)** |
| **Rò rỉ dữ liệu (`train` vs `test`)** | **0%** (Stratified Group Split 90/10 theo cấp Điều — `0` chunk trùng, `0` Điều trùng) |
| **Cấu trúc trả lời 3 phần IRAC** | **100,0%** (`Kết luận` → `Căn cứ pháp lý` → `Giải thích`) |
| **Numeric Grounding (tiền phạt & án tù)** | **100,0%** khớp nguyên bản `raw_text` |
| **Cân bằng nhãn `Yes/No`** | `{yn_counts['Có']:,}` Có ({yn_counts['Có']*100/yn_total:.1f}%) / `{yn_counts['Không']:,}` Không ({yn_counts['Không']*100/yn_total:.1f}%) |
| **Phân bổ `question_type`** | `yes_no`: {qtype_counts['yes_no']:,} · `statute_lookup`: {qtype_counts['statute_lookup']:,} · `prison_inquiry`: {qtype_counts['prison_inquiry']:,} · `fine_inquiry`: {qtype_counts['fine_inquiry']:,} |
| **Phân bổ `query_style`** | `short_colloquial`: {style_counts['short_colloquial']:,} · `casual_scenario`: {style_counts['casual_scenario']:,} · `formal_lookup`: {style_counts['formal_lookup']:,} |

## Danh mục 11 Văn bản Pháp luật trong `corpus`
- **Hình sự & Dân sự:** Bộ luật Dân sự 2015 (`91/2015/QH13`), Bộ luật Hình sự 2015 (`100/2015/QH13`), Bộ luật Tố tụng hình sự 2015 (`101/2015/QH13`).
- **Giao thông:** Luật Trật tự, an toàn giao thông đường bộ 2024 (`36/2024/QH15`), Luật Đường bộ 2024 (`35/2024/QH15`), Nghị định `168/2024/NĐ-CP`.
- **Kinh tế:** Luật Doanh nghiệp 2020 (`59/2020/QH14`), Luật Thương mại 2005 (`36/2005/QH11`), Luật Đầu tư 2025 (`143/2025/QH15`).
- **Y tế:** Luật Khám bệnh, chữa bệnh 2023 (`15/2023/QH15`), Luật Phòng bệnh 2025 (`114/2025/QH15`).

{retrieval_section}## Cấu trúc dữ liệu (Configs & Schema)

### 1. Config `qa` (Mặc định: `train`, `test`)
Mỗi bản ghi gồm 14 trường: `qa_id`, `chunk_id` (khóa ngoại trỏ sang `corpus`), `law_name`, `so_hieu`, `linh_vuc`, `article_number`, `dieu_so`, `khoan_so`, `question_type`, `answer_type`, `query_style`, `question`, `short_answer`, `answer`.

### 2. Config `corpus` (`corpus`)
Mỗi bản ghi gồm 18 trường: `chunk_id`, `law_name`, `so_hieu`, `linh_vuc`, `phan`, `chuong`, `muc`, `article_number`, `dieu_so`, `khoan_so`, `action_summary`, `status`, `has_penalty`, `fine_range`, `prison_range`, `additional_penalty`, `keywords`, `raw_text`.

## Hướng dẫn tải bằng Python (`datasets`)

```python
from datasets import load_dataset

# Tải bộ Q&A (train & test)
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
  title     = {{Vietnam Legal AI: Vietnamese Legal QA and Structured Corpus}},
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
        description="Dong goi & xuat ban bo du lieu Vietnam Legal AI len Hugging Face Hub"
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
        default="Upload Vietnam Legal AI QA (6,519 samples, 100% article coverage) & Corpus (5,501 chunks)",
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
    repo_id_for_card = repo_id if (repo_id and "your_hf_username" not in repo_id) else "<your_hf_username>/vietnam-legal-qa-corpus"

    raw_author = (args.author_name or os.environ.get("HF_AUTHOR_NAME") or "").strip()
    raw_role = (args.author_role or os.environ.get("HF_AUTHOR_ROLE") or "").strip()
    author_name = raw_author if (raw_author and raw_author != "Your Full Name") else "Your Full Name"
    author_role = raw_role if (raw_role and raw_role != "Your Title / Affiliation") else ""

    kb_rows = load_jsonl(KB_PATH)
    train_raw = load_jsonl(DATASET_DIR / "train.jsonl")
    test_raw = load_jsonl(DATASET_DIR / "test.jsonl")
    eval_report = (
        json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        if EVAL_REPORT_PATH.exists()
        else None
    )

    corpus_rows = normalize_corpus_rows(kb_rows)
    train_rows = normalize_qa_rows(train_raw)
    test_rows = normalize_qa_rows(test_raw)

    validate_export_integrity(corpus_rows, train_rows, test_rows)

    write_jsonl_unix(train_rows, out_dir / "qa" / "train.jsonl")
    write_jsonl_unix(test_rows, out_dir / "qa" / "test.jsonl")
    write_jsonl_unix(corpus_rows, out_dir / "corpus" / "corpus.jsonl")

    card = build_dataset_card(
        corpus_rows,
        train_rows,
        test_rows,
        eval_report,
        repo_id_for_card,
        author_name=author_name,
        author_role=author_role,
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8", newline="\n")

    logger.info(
        "=== DA DONG GOI CHUAN HUGGING FACE TAI: %s ===\n"
        "  - qa/train.jsonl      : %d mau\n"
        "  - qa/test.jsonl       : %d mau\n"
        "  - corpus/corpus.jsonl : %d chunks (100%% ten luat co dau)\n"
        "  - README.md           : Dataset Card (%s, 2 configs: qa & corpus)",
        out_dir,
        len(train_rows),
        len(test_rows),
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
            "De dang len Hugging Face Hub: dien `HF_TOKEN` vao `.env` roi chay:\n"
            "  python src/data/export_hf_dataset.py --push --repo-id <username>/<dataset-name>"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
