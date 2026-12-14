"""
Đóng gói và (tùy chọn) xuất bản bộ dữ liệu Vietnam Legal AI v3.0 lên Hugging Face Hub
theo mô hình multi-config trên cùng repository (`qa_v3`, `qa`, `corpus`):

- Config `qa_v3` (mặc định, 9 splits định dạng Parquet `qa_v3/<split>.parquet`, 25 cột Arrow):
  `train` (7.387), `test` (687), `test_real_queries` (26), `test_multihop` (41),
  `test_real_public` (41), `test_persona_scenario` (49), `test_broad_sanction` (46),
  `test_ood_external` (92), `test_abstention` (100) — tổng 8.469 dòng.
- Config `qa` (4 splits `v2.1` đóng băng, 6.997 dòng) & `corpus` (5.501 chunks):
  xuất đồng bộ sang Parquet để 100% tương thích multi-config builder của Hugging Face `datasets`.

Cách dùng:
  # 1. Đóng gói & kiểm định cục bộ tại `data/hf_export/`:
  python src/v3_upgrade/export_hf_dataset_v3.py

  # 2. Đẩy lên Hugging Face Hub (đọc `HF_TOKEN`, `HF_DATASET_REPO`, `HF_AUTHOR_NAME` từ `.env`):
  python src/v3_upgrade/export_hf_dataset_v3.py --push
"""

from __future__ import annotations

import argparse
from collections import Counter
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any, Optional

import pyarrow as pa
import pyarrow.parquet as pq

try:
    from src.common import (
        BASE_DIR,
        DATASET_DIR,
        ENV_FILE,
        KB_PATH,
        canonical_law_name,
        fix_law_names_in_text,
        load_env_file,
        load_json_optional,
        load_jsonl,
        setup_logging as _common_setup_logging,
        write_jsonl as write_jsonl_unix,
    )
    from src.curation.export_hf_dataset import (
        DEFAULT_OUT_DIR,
        EVAL_REPORT_V1_PATH,
        EVAL_REPORT_V2_PATH,
        LICENSE_ID,
        QA_SPLIT_FILES,
        SPOT_CHECK_STATS_PATH,
        _format_retrieval_section,
        _format_spot_check_section,
        normalize_corpus_rows,
        normalize_qa_rows_v2,
        validate_export_integrity,
    )
except ImportError:
    _ROOT = str(Path(__file__).resolve().parents[2])
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from src.common import (  # type: ignore[no-redef]
        BASE_DIR,
        DATASET_DIR,
        ENV_FILE,
        KB_PATH,
        canonical_law_name,
        fix_law_names_in_text,
        load_env_file,
        load_json_optional,
        load_jsonl,
        setup_logging as _common_setup_logging,
        write_jsonl as write_jsonl_unix,
    )
    from src.curation.export_hf_dataset import (  # type: ignore[no-redef]
        DEFAULT_OUT_DIR,
        EVAL_REPORT_V1_PATH,
        EVAL_REPORT_V2_PATH,
        LICENSE_ID,
        QA_SPLIT_FILES,
        SPOT_CHECK_STATS_PATH,
        _format_retrieval_section,
        _format_spot_check_section,
        normalize_corpus_rows,
        normalize_qa_rows_v2,
        validate_export_integrity,
    )

V3_DIR = DATASET_DIR / "v3"
ABLATION_REPORT_PATH = BASE_DIR / "data" / "eval" / "stage9_v3_ablation_report.json"

QA_V3_SPLIT_SOURCES: tuple[tuple[str, Path, bool], ...] = (
    ("train", V3_DIR / "train_v3.jsonl", False),
    ("test", DATASET_DIR / "test.jsonl", False),
    ("test_real_queries", DATASET_DIR / "test_real_queries.jsonl", False),
    ("test_multihop", DATASET_DIR / "test_multihop.jsonl", False),
    ("test_real_public", V3_DIR / "test_real_public_v3.jsonl", False),
    ("test_persona_scenario", V3_DIR / "test_persona_scenario.jsonl", False),
    ("test_broad_sanction", V3_DIR / "test_broad_sanction.jsonl", False),
    ("test_ood_external", V3_DIR / "test_ood_external.jsonl", False),
    ("test_abstention", V3_DIR / "test_abstention_v3.jsonl", True),
)

INTERNAL_TEST_SPLITS_V3 = (
    "test",
    "test_real_queries",
    "test_multihop",
    "test_real_public",
    "test_persona_scenario",
    "test_broad_sanction",
)

QA_COLUMNS_V3: tuple[str, ...] = (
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
    "source_repo",
    "persona",
    "human_likeness_score",
    "article_in_train_v3",
)

QA_V3_ARROW_SCHEMA = pa.schema(
    [
        ("qa_id", pa.string()),
        ("chunk_id", pa.string()),
        ("evidence_chunk_ids", pa.list_(pa.string())),
        ("law_name", pa.string()),
        ("so_hieu", pa.string()),
        ("linh_vuc", pa.string()),
        ("article_number", pa.string()),
        ("dieu_so", pa.string()),
        ("khoan_so", pa.string()),
        ("hop_type", pa.string()),
        ("question_type", pa.string()),
        ("answer_type", pa.string()),
        ("query_style", pa.string()),
        ("query_origin", pa.string()),
        ("lexical_overlap", pa.float64()),
        ("surface_noise_applied", pa.bool_()),
        ("question", pa.string()),
        ("question_clean", pa.string()),
        ("question_raw", pa.string()),
        ("short_answer", pa.string()),
        ("answer", pa.string()),
        ("source_repo", pa.string()),
        ("persona", pa.string()),
        ("human_likeness_score", pa.float64()),
        ("article_in_train_v3", pa.string()),
    ]
)

QA_V2_ARROW_SCHEMA = pa.schema(
    [
        ("qa_id", pa.string()),
        ("chunk_id", pa.string()),
        ("evidence_chunk_ids", pa.list_(pa.string())),
        ("law_name", pa.string()),
        ("so_hieu", pa.string()),
        ("linh_vuc", pa.string()),
        ("article_number", pa.string()),
        ("dieu_so", pa.string()),
        ("khoan_so", pa.string()),
        ("hop_type", pa.string()),
        ("question_type", pa.string()),
        ("answer_type", pa.string()),
        ("query_style", pa.string()),
        ("query_origin", pa.string()),
        ("lexical_overlap", pa.float64()),
        ("surface_noise_applied", pa.bool_()),
        ("question", pa.string()),
        ("question_clean", pa.string()),
        ("question_raw", pa.string()),
        ("short_answer", pa.string()),
        ("answer", pa.string()),
    ]
)

CORPUS_ARROW_SCHEMA = pa.schema(
    [
        ("chunk_id", pa.string()),
        ("law_name", pa.string()),
        ("so_hieu", pa.string()),
        ("linh_vuc", pa.string()),
        ("phan", pa.string()),
        ("chuong", pa.string()),
        ("muc", pa.string()),
        ("article_number", pa.string()),
        ("dieu_so", pa.string()),
        ("khoan_so", pa.string()),
        ("action_summary", pa.string()),
        ("status", pa.string()),
        ("has_penalty", pa.bool_()),
        ("fine_range", pa.string()),
        ("prison_range", pa.string()),
        ("additional_penalty", pa.string()),
        ("keywords", pa.list_(pa.string())),
        ("raw_text", pa.string()),
    ]
)


def setup_logging(verbose: bool = False) -> logging.Logger:
    return _common_setup_logging("export_hf_dataset_v3", verbose=verbose)


def _float_or_default(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    try:
        return round(float(val), 4)
    except (TypeError, ValueError):
        return default


def normalize_qa_rows_v3(qa_rows: list[dict], *, is_abstention_split: bool = False) -> list[dict]:
    """Chuẩn hóa 1 split v3.0 về đúng 25 cột Arrow đồng nhất không chứa None."""
    out: list[dict] = []
    for r in qa_rows:
        question_str = fix_law_names_in_text(str(r.get("question") or "").strip()) or ""
        clean_src = str(r.get("question_clean") or "").strip()
        question_clean = (
            fix_law_names_in_text(clean_src) or question_str if clean_src else question_str
        )
        question_raw = str(r.get("question_raw") or "").strip()
        source_repo = str(r.get("source_repo") or "").strip()
        persona = str(r.get("persona") or "").strip()
        h_score = _float_or_default(r.get("human_likeness_score"), -1.0)

        in_train_flag = r.get("article_in_train_v3")
        if in_train_flag is True:
            in_train_str = "true"
        elif in_train_flag is False:
            in_train_str = "false"
        else:
            in_train_str = "n/a"

        if is_abstention_split:
            rec = {
                "qa_id": str(r["qa_id"]).strip(),
                "chunk_id": "",
                "evidence_chunk_ids": [],
                "law_name": "",
                "so_hieu": "",
                "linh_vuc": str(r.get("linh_vuc") or "out_of_scope").strip(),
                "article_number": "",
                "dieu_so": "",
                "khoan_so": "",
                "hop_type": str(r.get("hop_type") or "out_of_scope").strip(),
                "question_type": str(r.get("question_type") or "out_of_scope").strip(),
                "answer_type": "abstention",
                "query_style": "out_of_scope",
                "query_origin": str(r.get("source") or "out_of_scope").strip(),
                "lexical_overlap": 0.0,
                "surface_noise_applied": False,
                "question": question_str,
                "question_clean": question_clean,
                "question_raw": question_raw,
                "short_answer": str(r.get("short_answer") or "ABSTAIN").strip(),
                "answer": str(r.get("answer") or "").strip(),
                "source_repo": source_repo,
                "persona": persona,
                "human_likeness_score": h_score,
                "article_in_train_v3": "n/a",
            }
            out.append(rec)
            continue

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
        rec = {
            "qa_id": str(r["qa_id"]).strip(),
            "chunk_id": cid,
            "evidence_chunk_ids": ev_ids,
            "law_name": canonical_law_name(so_hieu, str(r.get("law_name") or "")),
            "so_hieu": so_hieu,
            "linh_vuc": str(r.get("linh_vuc") or "").strip(),
            "article_number": str(r.get("article_number") or "").strip(),
            "dieu_so": str(r.get("dieu_so") or "").strip(),
            "khoan_so": str(r.get("khoan_so") or "").strip(),
            "hop_type": hop_type,
            "question_type": str(r.get("question_type") or "").strip(),
            "answer_type": str(r.get("answer_type") or "").strip(),
            "query_style": str(r.get("query_style") or "").strip(),
            "query_origin": str(r.get("query_origin") or "synthetic").strip(),
            "lexical_overlap": _float_or_default(r.get("lexical_overlap"), 0.0),
            "surface_noise_applied": bool(r.get("surface_noise_applied", False)),
            "question": question_str,
            "question_clean": question_clean,
            "question_raw": question_raw,
            "short_answer": fix_law_names_in_text(str(r.get("short_answer") or "").strip()) or "",
            "answer": fix_law_names_in_text(str(r.get("answer") or "").strip()) or "",
            "source_repo": source_repo,
            "persona": persona,
            "human_likeness_score": h_score,
            "article_in_train_v3": in_train_str,
        }
        out.append(rec)
    return out


def validate_v3_export_integrity(
    corpus_rows: list[dict],
    qa_v3_splits: dict[str, list[dict]],
) -> None:
    """Xác thực toàn vẹn config `qa_v3`: schema 25 cột, 100% IRAC, 0% leakage nội bộ."""
    corpus_by_id = {r["chunk_id"]: r for r in corpus_rows}
    irac_patterns = (
        re.compile(r"\*\*Kết luận[^*]*:\*\*"),
        re.compile(r"\*\*Căn cứ pháp lý[^*]*:\*\*"),
        re.compile(r"\*\*Giải thích[^*]*:\*\*"),
    )
    unacc_re = re.compile(r"\b(Bo luat|Luat |Nghi dinh)\b")

    for split_name, rows in qa_v3_splits.items():
        if not rows:
            raise ValueError(f"Split qa_v3/{split_name} dang rong.")
        if any(tuple(r.keys()) != QA_COLUMNS_V3 for r in rows):
            raise ValueError(f"Split qa_v3/{split_name} sai thu tu/ten cot QA_COLUMNS_V3.")

        seen_qids: set[str] = set()
        for r in rows:
            qid = r["qa_id"]
            if qid in seen_qids:
                raise ValueError(f"Split qa_v3/{split_name} trung lap qa_id: {qid}")
            seen_qids.add(qid)

            if not r["question"] or not r["question_clean"]:
                raise ValueError(f"Split qa_v3/{split_name} ({qid}) rong question.")

            if split_name == "test_abstention":
                if r["chunk_id"] or r["evidence_chunk_ids"] or r["short_answer"] != "ABSTAIN":
                    raise ValueError(f"Split test_abstention ({qid}) sai dinh dang abstention.")
                continue

            if r["chunk_id"] not in corpus_by_id:
                raise ValueError(f"Split qa_v3/{split_name} ({qid}) chunk_id khong ton tai: {r['chunk_id']}")
            ev_ids = r["evidence_chunk_ids"]
            if not ev_ids or any(cid not in corpus_by_id for cid in ev_ids):
                raise ValueError(f"Split qa_v3/{split_name} ({qid}) evidence_chunk_ids khong hop le.")
            if not r["short_answer"] or not r["answer"]:
                raise ValueError(f"Split qa_v3/{split_name} ({qid}) rong short_answer/answer.")
            if not all(pat.search(r["answer"]) for pat in irac_patterns):
                raise ValueError(f"Split qa_v3/{split_name} ({qid}) thieu 3 phan IRAC.")
            if unacc_re.search(r["law_name"]) or unacc_re.search(r["answer"]):
                raise ValueError(f"Split qa_v3/{split_name} ({qid}) con ten luat khong dau.")

    def collect_chunks_and_articles(rows: list[dict]) -> tuple[set[str], set[tuple[str, str]]]:
        cids: set[str] = set()
        arts: set[tuple[str, str]] = set()
        for r in rows:
            for cid in r["evidence_chunk_ids"]:
                cids.add(cid)
                doc = corpus_by_id[cid]
                arts.add((doc["so_hieu"], doc["dieu_so"]))
        return cids, arts

    train_cids, train_arts = collect_chunks_and_articles(qa_v3_splits["train"])
    internal_test_rows = [r for sp in INTERNAL_TEST_SPLITS_V3 for r in qa_v3_splits[sp]]
    test_cids, test_arts = collect_chunks_and_articles(internal_test_rows)
    leak_chunks = train_cids & test_cids
    leak_arts = train_arts & test_arts
    if leak_chunks or leak_arts:
        raise ValueError(
            f"Phat hien Data Leakage noi bo trong qa_v3! "
            f"leak_chunks={len(leak_chunks)}, leak_articles={len(leak_arts)}"
        )


def _format_ablation_section(ablation: Optional[dict]) -> str:
    if not ablation or not ablation.get("raft_v3"):
        return ""
    b = ablation.get("base_qwen25") or {}
    v21 = ablation.get("raft_v21") or {}
    v3 = ablation.get("raft_v3") or {}

    def pct(rep: dict, *path: str) -> str:
        cur: Any = rep
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                return "—"
            cur = cur[k]
        return f"{cur * 100:.2f}%" if isinstance(cur, (int, float)) else "—"

    lines = [
        "## Kết quả Ablation Study 3 chiều (`v3 Stage 4` — `Base Qwen2.5-7B` vs `RAFT v2.1` vs `RAFT v3.0`, `n = 1.108` mẫu)",
        "",
        "| Chỉ số trọng tâm | Base Qwen2.5-7B | RAFT v2.1 | **RAFT v3.0** |",
        "| :--- | :---: | :---: | :---: |",
        f"| **IRAC 3-Part (`test`, n=687)** | {pct(b, 'splits', 'test', 'irac_compliance')} | {pct(v21, 'splits', 'test', 'irac_compliance')} | **{pct(v3, 'splits', 'test', 'irac_compliance')}** |",
        f"| **Yes/No Macro-F1 (`test` full-hit)** | {pct(b, 'splits', 'test', 'yes_no_full_hit', 'macro_f1')} | {pct(v21, 'splits', 'test', 'yes_no_full_hit', 'macro_f1')} | **{pct(v3, 'splits', 'test', 'yes_no_full_hit', 'macro_f1')}** |",
        f"| **Exact Statute+Year (`test` full-hit)** | {pct(b, 'splits', 'test', 'citation_full_hit', 'exact_statute_year_acc')} | {pct(v21, 'splits', 'test', 'citation_full_hit', 'exact_statute_year_acc')} | **{pct(v3, 'splits', 'test', 'citation_full_hit', 'exact_statute_year_acc')}** |",
        f"| **Numeric Factuality (`test` full-hit)** | {pct(b, 'splits', 'test', 'numeric_full_hit', 'factuality')} | **{pct(v21, 'splits', 'test', 'numeric_full_hit', 'factuality')}** | {pct(v3, 'splits', 'test', 'numeric_full_hit', 'factuality')} |",
        f"| **Broad Sanction Completeness (`test_broad_sanction` full-hit)** | {pct(b, 'splits', 'test_broad_sanction', 'broad_completeness_full_hit')} | {pct(v21, 'splits', 'test_broad_sanction', 'broad_completeness_full_hit')} | **{pct(v3, 'splits', 'test_broad_sanction', 'broad_completeness_full_hit')}** |",
        f"| **False Refusal ↓ (`test_real_v3_combined` full-hit)** | 0.00% | {pct(v21, 'splits', 'test_real_v3_combined', 'false_refusal_rate_on_full_hit')} | **{pct(v3, 'splits', 'test_real_v3_combined', 'false_refusal_rate_on_full_hit')}** |",
        f"| **True Abstention ↑ (`test_abstention`, n=100)** | {pct(b, 'splits', 'test_abstention_v3', 'true_abstention_rate')} | **{pct(v21, 'splits', 'test_abstention_v3', 'true_abstention_rate')}** | **{pct(v3, 'splits', 'test_abstention_v3', 'true_abstention_rate')}** |",
        f"| **External OOD Exact Cite (`test_ood_external` full-hit, n=92)** | {pct(b, 'splits', 'test_ood_external', 'citation_full_hit', 'exact_statute_year_acc')} | {pct(v21, 'splits', 'test_ood_external', 'citation_full_hit', 'exact_statute_year_acc')} | **{pct(v3, 'splits', 'test_ood_external', 'citation_full_hit', 'exact_statute_year_acc')}** |",
        "",
    ]
    return "\n".join(lines)


def build_dataset_card_v3(
    corpus_rows: list[dict],
    qa_v3_splits: dict[str, list[dict]],
    qa_v2_splits: dict[str, list[dict]],
    spot_stats: Optional[dict],
    eval_v2: Optional[dict],
    eval_v1: Optional[dict],
    ablation_report: Optional[dict],
    repo_id_example: str,
    author_name: str,
    author_role: str,
) -> str:
    """Sinh `README.md` Dataset Card chuẩn 3 configs (`qa_v3`, `qa`, `corpus`) cho Hugging Face Hub."""
    v3_total = sum(len(v) for v in qa_v3_splits.values())
    v3_train = qa_v3_splits["train"]
    v3_in_scope_rows = [r for sp, rows in qa_v3_splits.items() if sp != "test_abstention" for r in rows]

    corpus_by_id = {r["chunk_id"]: r for r in corpus_rows}
    total_dieu = len({(r["so_hieu"], r["dieu_so"]) for r in corpus_rows})
    cov_dieu = len(
        {(corpus_by_id[cid]["so_hieu"], corpus_by_id[cid]["dieu_so"]) for r in v3_in_scope_rows for cid in r["evidence_chunk_ids"]}
    )

    v2_total = sum(len(v) for v in qa_v2_splits.values())
    train_v3_articles = len({(r["so_hieu"], r["dieu_so"]) for r in v3_train})
    v3_human_scores = [r["human_likeness_score"] for r in v3_train if r["human_likeness_score"] >= 0]
    mean_p_human = sum(v3_human_scores) / len(v3_human_scores) if v3_human_scores else 0.0
    qtype_counts = Counter(r["question_type"] for r in v3_in_scope_rows)

    retrieval_section = _format_retrieval_section(eval_v2, eval_v1)
    spot_check_section = _format_spot_check_section(spot_stats)
    ablation_section = _format_ablation_section(ablation_report)
    author_line = f"**{author_name}** — {author_role}" if author_role else f"**{author_name}**"

    yaml_splits_v3 = "\n".join(
        f"  - split: {sp}\n    path: qa_v3/{sp}.parquet" for sp, _, _ in QA_V3_SPLIT_SOURCES
    )

    return f"""---
language:
- vi
license: {LICENSE_ID}
pretty_name: Vietnam Legal AI QA (v3.0 & v2.1) & Structured Corpus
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
- ood-benchmark
- abstention
configs:
- config_name: qa_v3
  default: true
  data_files:
{yaml_splits_v3}
- config_name: qa
  data_files:
  - split: train
    path: qa/train.parquet
  - split: test
    path: qa/test.parquet
  - split: test_real_queries
    path: qa/test_real_queries.parquet
  - split: test_multihop
    path: qa/test_multihop.parquet
- config_name: corpus
  data_files:
  - split: corpus
    path: corpus/corpus.parquet
---

# Vietnam Legal AI — Vietnamese Legal QA (`v3.0` & `v2.1`) & Structured Corpus

Bộ dữ liệu Hỏi–Đáp pháp lý tiếng Việt kèm kho văn bản quy phạm pháp luật có cấu trúc (**{len(corpus_rows):,} chunks** từ **11 văn bản luật cập nhật 2024–2025**, **{total_dieu:,} Điều**), cung cấp song song **2 phiên bản đối chứng nghiên cứu**:
- **Config `qa_v3` *(mặc định — `v3.0`, {v3_total:,} dòng / 9 splits)*:** Phiên bản nâng cấp bổ sung Decision Tree Human-Likeness Verifier (5-Fold CV Acc `86,23%`), `432/432` Điều khái quát chế tài (`broad_sanction`), `826` tình huống diễn đàn & 6 vai diễn đời thực, tinh lọc `760` câu máy móc `v2.1`, **External OOD Benchmark** (`92` câu Zalo/ALQAC) và **`test_abstention`** (`100` câu ngoài phạm vi).
- **Config `qa` *(`v2.1` Baseline Gốc — {v2_total:,} dòng / 4 splits)*:** Phiên bản đóng băng phục vụ tái lập & đối chứng trực tiếp.
- **Config `corpus` *({len(corpus_rows):,} chunks)*:** Kho tri thức cấu trúc `Phần → Chương → Mục → Điều → Khoản`.

## So sánh Tổng quan `v2.1` (Baseline Gốc) vs `v3.0` (Research Upgrade)

| Hạng mục kiểm định | `qa` (`v2.1` Baseline) | **`qa_v3` (`v3.0` Update)** |
| :--- | :---: | :---: |
| **Tổng quy mô** | {v2_total:,} dòng (4 splits) | **{v3_total:,} dòng (9 splits)** |
| **Tập huấn luyện (`train`)** | 6.243 mẫu | **7.387 mẫu** (`{train_v3_articles:,}` Điều độc lập) |
| **Độ phủ cấp Điều (`11` văn bản)** | 2.614 / 2.614 (100,0%) | **{cov_dieu:,} / {total_dieu:,} ({100.0 * cov_dieu / max(1, total_dieu):.2f}%)** |
| **Rò rỉ dữ liệu nội bộ (`train` vs internal `test*`)** | **0%** | **0%** (`0` chunk trùng, `0` Điều trùng) |
| **Kiểm định giọng người (Decision Tree `v3.0`)** | `mean_p = 0,3564` | **`mean_p = {mean_p_human:.4f}`** (CV Acc `86,23%`, AUC `0,8887`) |
| **Câu hỏi khái quát chế tài (`broad_sanction`)** | 0 | **432 / 432 Điều** (`386` train + `46` test) |
| **Tình huống thật & Kể chuyện 6 vai** | 67 câu thật (`26` test) | **826 mẫu mới** (`357` diễn đàn + `469` 6 vai) + `52` công khai |
| **External OOD & Abstention Test** | `0` OOD / `30` Abstention | **`92` OOD (Zalo + ALQAC)** + **`100` `test_abstention`** |
| **Phân bổ `question_type` (`qa_v3` in-scope)** | `yes_no`, `statute_lookup`, `prison`, `fine` | `yes_no`: {qtype_counts['yes_no']:,} · `statute_lookup`: {qtype_counts['statute_lookup']:,} · `prison`: {qtype_counts['prison_inquiry']:,} · `fine`: {qtype_counts['fine_inquiry']:,} · `broad_sanction`: {qtype_counts['broad_sanction_inquiry']:,} |

### Chi tiết 9 Splits của Config `qa_v3`
| Split | Số dòng | Mô tả |
| :--- | ---: | :--- |
| `train` | {len(qa_v3_splits['train']):,} | Tập huấn luyện `v3.0` (đã tinh lọc 760 câu máy móc `v2.1` + bổ sung Broad Sanctions, Forum & 6-Persona) |
| `test` | {len(qa_v3_splits['test']):,} | Tập kiểm thử chuẩn đóng băng từ `v2.1` (0% rò rỉ Điều) |
| `test_real_queries` | {len(qa_v3_splits['test_real_queries']):,} | 26 câu hỏi thật từ 6 cộng tác viên (có song song `question_raw` & `question`) |
| `test_multihop` | {len(qa_v3_splits['test_multihop']):,} | 41 câu hỏi đa điều luật (`evidence_chunk_ids` $\\ge 2$) |
| `test_real_public` | {len(qa_v3_splits['test_real_public']):,} | 41 câu hỏi diễn đàn công khai (`tuvanphapluat`) đã chuẩn hóa đáp án 2024–2025 |
| `test_persona_scenario` | {len(qa_v3_splits['test_persona_scenario']):,} | 49 tình huống kể chuyện theo 6 vai diễn đời thực |
| `test_broad_sanction` | {len(qa_v3_splits['test_broad_sanction']):,} | 46 câu hỏi khái quát toàn Điều chế tài (`0%` rò rỉ Điều) |
| `test_ood_external` | {len(qa_v3_splits['test_ood_external']):,} | 92 câu External OOD từ ALQAC & Zalo Legal (kèm cờ `article_in_train_v3`) |
| `test_abstention` | {len(qa_v3_splits['test_abstention']):,} | 100 câu ngoài phạm vi 11 bộ luật (Lao động, HNGĐ, Đất đai, BHXH, Thuế, Cư trú...) |

{ablation_section}{spot_check_section}## Danh mục 11 Văn bản Pháp luật trong `corpus`
- **Hình sự & Dân sự:** Bộ luật Dân sự 2015 (`91/2015/QH13`), Bộ luật Hình sự 2015 (`100/2015/QH13`), Bộ luật Tố tụng hình sự 2015 (`101/2015/QH13`).
- **Giao thông:** Luật Trật tự, an toàn giao thông đường bộ 2024 (`36/2024/QH15`), Luật Đường bộ 2024 (`35/2024/QH15`), Nghị định `168/2024/NĐ-CP`.
- **Kinh tế:** Luật Doanh nghiệp 2020 (`59/2020/QH14`), Luật Thương mại 2005 (`36/2005/QH11`), Luật Đầu tư 2025 (`143/2025/QH15`).
- **Y tế:** Luật Khám bệnh, chữa bệnh 2023 (`15/2023/QH15`), Luật Phòng bệnh 2025 (`114/2025/QH15`).

{retrieval_section}## Cấu trúc dữ liệu (Configs & Schema)

### 1. Config `qa_v3` (Mặc định — 9 splits, 25 trường Arrow đồng nhất)
- **21 trường chuẩn kế thừa từ `qa` (`v2.1`):** `qa_id`, `chunk_id`, `evidence_chunk_ids`, `law_name`, `so_hieu`, `linh_vuc`, `article_number`, `dieu_so`, `khoan_so`, `hop_type`, `question_type`, `answer_type`, `query_style`, `query_origin`, `lexical_overlap`, `surface_noise_applied`, `question`, `question_clean`, `question_raw`, `short_answer`, `answer`.
- **4 trường mở rộng `v3.0`:**
  - `source_repo` (`string`): Kho nguồn công khai đối với mẫu diễn đàn / OOD / abstention (`""` nếu tự sinh).
  - `persona` (`string`): Vai diễn đối với mẫu `persona_scenario_v3`.
  - `human_likeness_score` (`float64`): Xác suất giống giọng người từ Decision Tree `v3.0` (`-1.0` nếu chưa chấm).
  - `article_in_train_v3` (`string`): `"true"` | `"false"` (chỉ đánh dấu trên `test_ood_external` để lọc Strict Unseen-Article OOD; `"n/a"` với split khác).

### 2. Config `qa` (`v2.1` Baseline Gốc — 4 splits, 21 trường) & Config `corpus` (18 trường)
Giữ nguyên schema tương thích ngược của bản `v2.1`.

## Hướng dẫn tải bằng Python (`datasets`)

```python
from datasets import load_dataset

# 1. Tải bản nâng cấp v3.0 đầy đủ 9 splits (mặc định)
qa_v3 = load_dataset("{repo_id_example}", "qa_v3")
print(qa_v3)

# 2. Tải bản Baseline Gốc v2.1 (4 splits đóng băng)
qa_v21 = load_dataset("{repo_id_example}", "qa")

# 3. Tải kho văn bản nguồn (5.501 chunks)
corpus_ds = load_dataset("{repo_id_example}", "corpus")
```

## Tác giả & Trích dẫn (Author & Citation)
- **Tác giả / Chủ nhiệm dự án:** {author_line}

```bibtex
@dataset{{vietnam_legal_ai_qa_corpus_2026,
  title     = {{Vietnam Legal AI (v3.0): Human-Centric Vietnamese Legal QA, OOD Benchmark and Structured Corpus}},
  author    = {{{author_name}}},
  note      = {{{author_role or 'Vietnam Legal AI Research Project'}}},
  year      = {{2026}},
  publisher = {{Hugging Face}},
  url       = {{https://huggingface.co/datasets/{repo_id_example}}}
}}
```

## Nguồn dữ liệu & Giấy phép (`{LICENSE_ID}`)
- Văn bản quy phạm pháp luật gốc từ `vbpl.vn` qua kho mở `th1nhng0/vietnamese-legal-documents`.
- Câu hỏi cộng đồng và benchmark OOD mở rộng ở `v3.0` được trích lọc, ẩn danh PII và tái sinh đáp án theo luật 2024–2025 từ các bộ dữ liệu công khai: `phamson02/tuvanphapluat`, `GreenNode/zalo-ai-legal-text-retrieval-vn`, và `another-symato/VMTEB-ALQAC-retrieval`.
- Phát hành theo giấy phép **{LICENSE_ID}** (chỉ phục vụ nghiên cứu học thuật & phi thương mại, không thay thế tư vấn pháp lý chính thức).
"""


def write_parquet_dir(
    splits: dict[str, list[dict]],
    target_dir: Path,
    schema: pa.Schema,
) -> None:
    """Ghi sạch toàn bộ splits dưới dạng Snappy Parquet, tự động xóa file cũ (kể cả JSONL) trong thư mục."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for old_file in target_dir.glob("*"):
        if old_file.is_file():
            old_file.unlink()
    for sp, rows in splits.items():
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, target_dir / f"{sp}.parquet", compression="snappy")


def push_v3_to_hub(
    export_dir: Path,
    repo_id: str,
    *,
    private: bool,
    commit_message: str,
    logger: logging.Logger,
) -> None:
    """Đẩy `export_dir` lên Hugging Face Hub và dọn các file `.jsonl` cũ để tránh xung đột builder."""
    load_env_file(ENV_FILE)
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token or hf_token == "your_huggingface_write_token_here":
        raise RuntimeError(f"Chua cau hinh `HF_TOKEN` hop le trong {ENV_FILE}.")
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    logger.info("Dang upload %s -> https://huggingface.co/datasets/%s ...", export_dir, repo_id)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
        delete_patterns=["qa/*.jsonl", "corpus/*.jsonl"],
    )
    logger.info("=== UPLOAD THANH CONG: https://huggingface.co/datasets/%s ===", repo_id)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dong goi & xuat ban Vietnam Legal AI v3.0 (cung v2.1 & corpus) len Hugging Face Hub"
    )
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--repo-id", default=None)
    p.add_argument("--author-name", default=None)
    p.add_argument("--author-role", default=None)
    p.add_argument("--push", action="store_true")
    p.add_argument("--private", action="store_true")
    p.add_argument(
        "--commit-message",
        default="Upload Vietnam Legal AI v3.0 (qa_v3: 8,469 rows / 9 splits Parquet) alongside v2.1 (qa) & corpus",
    )
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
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

    corpus_rows = normalize_corpus_rows(load_jsonl(KB_PATH))
    qa_v2_splits = {
        sp: normalize_qa_rows_v2(load_jsonl(DATASET_DIR / fname))
        for sp, fname in QA_SPLIT_FILES
    }
    validate_export_integrity(corpus_rows, qa_v2_splits)

    qa_v3_splits = {
        sp: normalize_qa_rows_v3(load_jsonl(src_path), is_abstention_split=is_abs)
        for sp, src_path, is_abs in QA_V3_SPLIT_SOURCES
    }
    validate_v3_export_integrity(corpus_rows, qa_v3_splits)

    write_parquet_dir(qa_v2_splits, out_dir / "qa", QA_V2_ARROW_SCHEMA)
    write_parquet_dir(qa_v3_splits, out_dir / "qa_v3", QA_V3_ARROW_SCHEMA)
    write_parquet_dir({"corpus": corpus_rows}, out_dir / "corpus", CORPUS_ARROW_SCHEMA)

    card = build_dataset_card_v3(
        corpus_rows,
        qa_v3_splits,
        qa_v2_splits,
        load_json_optional(SPOT_CHECK_STATS_PATH),
        load_json_optional(EVAL_REPORT_V2_PATH),
        load_json_optional(EVAL_REPORT_V1_PATH),
        load_json_optional(ABLATION_REPORT_PATH),
        repo_id_for_card,
        author_name=author_name,
        author_role=author_role,
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8", newline="\n")

    logger.info(
        "=== DA DONG GOI CHUAN HUGGING FACE v3.0 TAI: %s ===\n"
        "  - qa_v3/ (9 Parquet splits) : %d dong\n"
        "  - qa/    (4 Parquet splits) : %d dong (v2.1 tuong thich nguoc)\n"
        "  - corpus/corpus.parquet     : %d chunks\n"
        "  - README.md                 : Dataset Card (configs: qa_v3 [default], qa, corpus)",
        out_dir,
        sum(len(v) for v in qa_v3_splits.values()),
        sum(len(v) for v in qa_v2_splits.values()),
        len(corpus_rows),
    )

    if args.push:
        if not repo_id or "your_hf_username" in repo_id:
            logger.error("Hay cau hinh `HF_DATASET_REPO` trong `.env` hoac truyen `--repo-id`.")
            return 1
        if author_name == "Your Full Name":
            logger.error("Hay cau hinh `HF_AUTHOR_NAME` trong `.env` hoac truyen `--author-name`.")
            return 1
        push_v3_to_hub(
            out_dir,
            repo_id,
            private=args.private,
            commit_message=args.commit_message,
            logger=logger,
        )
    else:
        logger.info(
            "De dang len Hugging Face Hub, chay:\n  python src/v3_upgrade/export_hf_dataset_v3.py --push"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
