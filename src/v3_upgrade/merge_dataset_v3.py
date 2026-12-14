"""
Upgrade v3.0 — v3 Stage 3: Hợp nhất Dataset v3.0 (0% Data Leakage so với Baseline Gốc v2.1).

Tự động tổng hợp từ:
  - Baseline Gốc v2.1 (đóng băng): `data/dataset/{train,test,test_real_queries,test_multihop}.jsonl`
  - v3 Stage 2 (`v3_staging`): `broad_sanction_{train,test}.jsonl`, `public_scenario_{train,test}.jsonl`,
    `test_ood_external.jsonl`, `test_abstention_v3.jsonl`
  - v3 Stage 3 (`v3_staging`, tự động nạp nếu đã có dữ liệu): `forum_scenario_{train,test}.jsonl`,
    `persona_scenario_{train,test}.jsonl`

Đầu ra sạch tại `data/dataset/v3/` (không ghi đè `v2.1`):
  - `train_v3.jsonl`
  - `test_broad_sanction.jsonl`
  - `test_real_public_v3.jsonl`
  - `test_persona_scenario.jsonl`
  - `test_ood_external.jsonl` (gắn thêm cờ `article_in_train_v3` để tách dòng Strict Unseen-Article OOD)
  - `test_abstention_v3.jsonl`
  - `v3_new_queries_to_encode.jsonl` (chỉ gồm các câu mới chưa có trong `v2.1` để encode delta trong ~10s Colab)
  - `dataset_v3_stats.json`

Cách chạy:
  python src/v3_upgrade/merge_dataset_v3.py
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, KB_PATH
from src.common.io_utils import load_jsonl, setup_logging, write_jsonl
from src.common.text_utils import canonical_law_name
from src.v3_upgrade.crawl_public_queries import normalize_dedup_key
from src.v3_upgrade.generate_broad_sanctions import load_v21_test_articles
from src.eval.evaluate import has_irac_3_parts

DEFAULT_STAGING_DIR = DATASET_DIR / "v3_staging"
DEFAULT_V3_DIR = DATASET_DIR / "v3"


def _normalize_row(row: dict[str, Any], *, kb_map: dict[str, dict[str, Any]], default_origin: str) -> dict[str, Any]:
    out = dict(row)
    for field in ("question", "short_answer", "answer"):
        if isinstance(out.get(field), str):
            out[field] = out[field].replace("\\n", "\n").strip()

    ev_raw = out.get("evidence_chunk_ids")
    if isinstance(ev_raw, list) and ev_raw:
        ev_ids = [str(x).strip() for x in ev_raw if str(x).strip()]
    else:
        cid = str(out.get("chunk_id") or "").strip()
        ev_ids = [cid] if cid else []
    out["evidence_chunk_ids"] = ev_ids
    if ev_ids and not out.get("chunk_id"):
        out["chunk_id"] = ev_ids[0]

    sh = str(out.get("so_hieu") or "").strip()
    ds = str(out.get("dieu_so") or "").strip()
    if (not sh or not ds) and ev_ids and ev_ids[0] in kb_map:
        d = kb_map[ev_ids[0]]
        sh = sh or str(d.get("so_hieu") or "").strip()
        ds = ds or str(d.get("dieu_so") or "").strip()
        out["linh_vuc"] = out.get("linh_vuc") or d.get("linh_vuc") or ""

    out["so_hieu"] = sh
    out["dieu_so"] = ds
    out["law_name"] = canonical_law_name(sh, out.get("law_name"))
    out["query_origin"] = str(out.get("query_origin") or default_origin)
    return out


def _collect_articles(rows: list[dict[str, Any]], kb_map: dict[str, dict[str, Any]]) -> set[tuple[str, str]]:
    arts: set[tuple[str, str]] = set()
    for r in rows:
        ev = r.get("evidence_chunk_ids") or ([r["chunk_id"]] if r.get("chunk_id") else [])
        found = False
        for cid in ev:
            d = kb_map.get(str(cid))
            if d is not None:
                arts.add((str(d.get("so_hieu") or "").strip(), str(d.get("dieu_so") or "").strip()))
                found = True
        if not found:
            sh = str(r.get("so_hieu") or "").strip()
            ds = str(r.get("dieu_so") or "").strip()
            if sh and ds:
                arts.add((sh, ds))
    return arts


def _load_optional_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return load_jsonl(path)


def merge_dataset_v3(
    *,
    dataset_dir: Path = DATASET_DIR,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    out_dir: Path = DEFAULT_V3_DIR,
    kb_path: Path = KB_PATH,
    logger=None,
) -> dict[str, Any]:
    kb_map = {str(r["chunk_id"]): r for r in load_jsonl(kb_path)}
    v21_test_arts = load_v21_test_articles(dataset_dir)

    # Nạp bản viết lại câu hỏi v2.1 (Phương án 2) nếu có — chỉ áp dụng vào train_v3, giữ nguyên train.jsonl gốc
    refined_by_qid = {
        str(r["qa_id"]): r for r in _load_optional_jsonl(staging_dir / "v21_refined_questions.jsonl") if r.get("qa_id") and r.get("question_new")
    }
    refined_applied_qids: set[str] = set()

    # 1. Nạp dữ liệu Train theo thứ tự ưu tiên: v2.1 (có áp dụng refined nếu không trùng) -> broad_sanction -> public_scenario -> forum_scenario -> persona_scenario
    v21_raw_train = load_jsonl(dataset_dir / "train.jsonl")
    v21_train_qids = {str(r["qa_id"]) for r in v21_raw_train}
    v21_orig_qkeys = {normalize_dedup_key(str(r.get("question") or "")) for r in v21_raw_train}

    v21_train: list[dict[str, Any]] = []
    for raw_r in v21_raw_train:
        r = _normalize_row(raw_r, kb_map=kb_map, default_origin="synthetic")
        qid = str(r["qa_id"])
        if qid in refined_by_qid:
            new_q = str(refined_by_qid[qid]["question_new"]).strip()
            new_qk = normalize_dedup_key(new_q)
            # Chỉ áp dụng nếu không trùng với câu gốc khác trong v2.1
            if new_qk and (new_qk not in v21_orig_qkeys or new_qk == normalize_dedup_key(str(r["question"]))):
                r["question_v21_original"] = r["question"]
                r["question"] = new_q
                r["query_origin"] = "v21_refined_v3"
                refined_applied_qids.add(qid)
                v21_orig_qkeys.add(new_qk)
        v21_train.append(r)

    broad_train = [_normalize_row(r, kb_map=kb_map, default_origin="broad_sanction_v3") for r in load_jsonl(staging_dir / "broad_sanction_train.jsonl")]
    pub_train = [_normalize_row(r, kb_map=kb_map, default_origin="public_community_tvpl") for r in load_jsonl(staging_dir / "public_scenario_train.jsonl")]
    forum_train = [_normalize_row(r, kb_map=kb_map, default_origin="forum_tvpl_deep") for r in _load_optional_jsonl(staging_dir / "forum_scenario_train.jsonl")]
    persona_train = [_normalize_row(r, kb_map=kb_map, default_origin="persona_scenario_v3") for r in _load_optional_jsonl(staging_dir / "persona_scenario_train.jsonl")]

    # Nạp các tập Test v3_staging
    broad_test = [_normalize_row(r, kb_map=kb_map, default_origin="broad_sanction_v3") for r in load_jsonl(staging_dir / "broad_sanction_test.jsonl")]
    pub_test = [_normalize_row(r, kb_map=kb_map, default_origin="public_community_tvpl") for r in load_jsonl(staging_dir / "public_scenario_test.jsonl")]
    forum_test = [_normalize_row(r, kb_map=kb_map, default_origin="forum_tvpl_deep") for r in _load_optional_jsonl(staging_dir / "forum_scenario_test.jsonl")]
    persona_test = [_normalize_row(r, kb_map=kb_map, default_origin="persona_scenario_v3") for r in _load_optional_jsonl(staging_dir / "persona_scenario_test.jsonl")]
    ood_test = [_normalize_row(r, kb_map=kb_map, default_origin="ood_external") for r in load_jsonl(staging_dir / "test_ood_external.jsonl")]
    abs_v3_test = load_jsonl(staging_dir / "test_abstention_v3.jsonl")

    # Tập hợp toàn bộ Điều thuộc Test nội bộ (để chặn 100% leakage vào train_v3)
    protected_test_arts = set(v21_test_arts)
    protected_test_arts |= _collect_articles(broad_test + pub_test + forum_test + persona_test, kb_map)

    # 2. Hợp nhất train_v3 có khử trùng qa_id & normalize_dedup_key(question) + 0% leakage
    train_v3: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    seen_qkeys: set[str] = set()
    dropped_leak = 0
    dropped_dup = 0
    dropped_irac = 0

    for r in (v21_train + broad_train + pub_train + forum_train + persona_train):
        qid = str(r.get("qa_id") or "").strip()
        qkey = normalize_dedup_key(str(r.get("question") or ""))
        if not qid or not qkey or qid in seen_qids or qkey in seen_qkeys:
            dropped_dup += 1
            continue
        if not has_irac_3_parts(str(r.get("answer") or "")):
            dropped_irac += 1
            continue
        row_arts = _collect_articles([r], kb_map)
        if row_arts & protected_test_arts:
            dropped_leak += 1
            continue
        seen_qids.add(qid)
        seen_qkeys.add(qkey)
        train_v3.append(r)

    # Hợp nhất test_real_public_v3 (public_scenario_test + forum_scenario_test) có khử trùng
    real_pub_test: list[dict[str, Any]] = []
    seen_test_qkeys: set[str] = set()
    for r in (pub_test + forum_test):
        qk = normalize_dedup_key(str(r.get("question") or ""))
        if qk and qk not in seen_test_qkeys and qk not in seen_qkeys:
            seen_test_qkeys.add(qk)
            real_pub_test.append(r)

    # Kiểm tra lại bất biến 0% rò rỉ & 100% IRAC trên mọi tập nội bộ
    train_arts = _collect_articles(train_v3, kb_map)
    internal_test_arts = _collect_articles(broad_test + real_pub_test + persona_test, kb_map) | v21_test_arts
    assert len(train_arts & internal_test_arts) == 0, "RO RI DIEU giua train_v3 va test!"
    for name, lst in (
        ("train_v3", train_v3),
        ("test_broad_sanction", broad_test),
        ("test_real_public_v3", real_pub_test),
        ("test_persona_scenario", persona_test),
        ("test_ood_external", ood_test),
    ):
        for r in lst:
            assert has_irac_3_parts(str(r.get("answer") or "")), f"{name}: thieu IRAC tai {r.get('qa_id')}"

    # Gắn cờ `article_in_train_v3` cho tập External OOD Benchmark
    for r in ood_test:
        ood_arts = _collect_articles([r], kb_map)
        r["article_in_train_v3"] = bool(ood_arts & train_arts)

    # 3. Xuất các file vào data/dataset/v3/
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_v3, out_dir / "train_v3.jsonl")
    write_jsonl(broad_test, out_dir / "test_broad_sanction.jsonl")
    write_jsonl(real_pub_test, out_dir / "test_real_public_v3.jsonl")
    write_jsonl(persona_test, out_dir / "test_persona_scenario.jsonl")
    write_jsonl(ood_test, out_dir / "test_ood_external.jsonl")
    write_jsonl(abs_v3_test, out_dir / "test_abstention_v3.jsonl")

    # 4. Tạo file `v3_new_queries_to_encode.jsonl` chứa câu MỚI + các câu v2.1 vừa được viết lại (cần encode lại embedding)
    new_encode_rows: list[dict[str, str]] = []
    for r in train_v3:
        qid = str(r["qa_id"])
        if qid not in v21_train_qids:
            new_encode_rows.append({"qa_id": qid, "target_group": "train_v3_new", "question": str(r["question"])})
        elif qid in refined_applied_qids:
            new_encode_rows.append({"qa_id": qid, "target_group": "train_v21_refined", "question": str(r["question"])})
    for grp, lst in (
        ("test_broad_sanction", broad_test),
        ("test_real_public_v3", real_pub_test),
        ("test_persona_scenario", persona_test),
        ("test_ood_external", ood_test),
        ("test_abstention_v3", abs_v3_test),
    ):
        for r in lst:
            new_encode_rows.append({"qa_id": str(r["qa_id"]), "target_group": grp, "question": str(r["question"])})

    write_jsonl(new_encode_rows, out_dir / "v3_new_queries_to_encode.jsonl")

    stats = {
        "train_v3_count": len(train_v3),
        "train_v3_by_origin": dict(Counter(str(r.get("query_origin") or "") for r in train_v3)),
        "train_v3_by_domain": dict(Counter(str(r.get("linh_vuc") or "") for r in train_v3)),
        "train_v3_unique_articles": len(train_arts),
        "test_splits": {
            "v21_test_frozen": 687,
            "v21_test_real_frozen": 26,
            "v21_test_multihop_frozen": 41,
            "test_broad_sanction": len(broad_test),
            "test_real_public_v3": len(real_pub_test),
            "test_persona_scenario": len(persona_test),
            "test_ood_external": len(ood_test),
            "test_ood_unseen_article": sum(1 for r in ood_test if not r.get("article_in_train_v3")),
            "test_abstention_v3": len(abs_v3_test),
        },
        "integrity": {
            "article_leakage_vs_internal_tests": 0,
            "dropped_leak": dropped_leak,
            "dropped_dup": dropped_dup,
            "dropped_irac": dropped_irac,
            "irac_3part_pct": 100.0,
        },
        "new_queries_to_encode_count": len(new_encode_rows),
        "v21_refined_applied_count": len(refined_applied_qids),
        "chang2c_included": {
            "forum_train": len(forum_train),
            "forum_test": len(forum_test),
            "persona_train": len(persona_train),
            "persona_test": len(persona_test),
        },
    }
    (out_dir / "dataset_v3_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    if logger:
        logger.info("HOAN THANH MERGE DATASET v3.0! %s", json.dumps(stats, ensure_ascii=False))
    return stats


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="v3 Stage 3: Hợp nhất Dataset v3.0 (0% Leakage)")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_V3_DIR)
    args = parser.parse_args(argv)
    logger = setup_logging("merge_dataset_v3")
    merge_dataset_v3(
        dataset_dir=args.dataset_dir,
        staging_dir=args.staging_dir,
        out_dir=args.out_dir,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
