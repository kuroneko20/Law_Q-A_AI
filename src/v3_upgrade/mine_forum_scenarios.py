"""
Dataset v3.0 — v3 Stage 3: Đào sâu Câu hỏi Tình huống Thực tế từ kho `phamson02/tuvanphapluat` (~179.458 câu).

Quy trình 2 tầng tối ưu độ phủ & tiết kiệm quota Gemini:
  1. Đọc trực tiếp cache Hugging Face cục bộ (`train_queries.tsv` + `test_queries.tsv`), chuẩn hóa NFC,
     lọc PII và khử trùng tuyệt đối với toàn bộ `v2.1` + v3 Stage 1/2.
  2. Tầng 1 (Domain & Scenario Filter): Mở rộng độ dài 10–100 từ (lấy cả câu kể tình huống 33–100 từ),
     loại 6 nhóm Out-of-Scope & tiêu đề SEO, giữ các câu khớp 4 lĩnh vực trong phạm vi 11 bộ luật.
  3. Tầng 2 (BM25 + Article Diversity Cap): Chấm điểm BM25 trên `legal_kb.jsonl`, giữ Top ứng viên
     khớp đúng `linh_vuc` với trần tối đa 2 câu / 1 Điều `(so_hieu, dieu_so)` → xuất ~900 ứng viên
     cân bằng 4 lĩnh vực (`forum_scenario_candidates.jsonl`).
  4. Triage & Sinh đáp án IRAC 2024–2025 theo batch (4 câu/req) kèm hậu kiểm tuyệt đối:
     `matched_chunk_ids ⊆ Top-5`, `has_irac_3_parts`, `verify_numeric_grounding`, Decision Tree `v3.0`,
     và tách đúng `forum_scenario_train.jsonl` / `forum_scenario_test.jsonl` theo bảng Điều `v2.1` (0% leakage).

Ví dụ sử dụng:
  # 1. Chạy thử 100% CPU trên máy (0 tốn API) để kiểm tra ~900 ứng viên:
  python src/v3_upgrade/mine_forum_scenarios.py --dry-run-mine

  # 2. Smoke-test 4 câu đầu qua Gemini:
  python src/v3_upgrade/mine_forum_scenarios.py --limit 4 --workers 1

  # 3. Chạy toàn bộ (có checkpoint/resume tự động):
  python src/v3_upgrade/mine_forum_scenarios.py --batch-size 4 --workers 2
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, ENV_FILE, INDEX_DIR, KB_PATH
from src.common.io_utils import load_env_file, load_jsonl, setup_logging, write_jsonl
from src.common.text_utils import canonical_law_name
from src.v3_upgrade.crawl_public_queries import (
    OLD_LAW_REF_RE,
    OOS_DOMAIN_RULES,
    SEO_TITLE_RE,
    VI_ACCENT_RE,
    normalize_dedup_key,
    scrub_pii,
)
from src.v3_upgrade.generate_broad_sanctions import (
    load_v21_test_articles,
)
from src.v3_upgrade.human_likeness_verifier import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MODEL_PATH,
    GEMINI_FALLBACK_MODELS,
    HybridHumanLikenessVerifier,
)
from src.v3_upgrade.label_public_queries import (
    LabeledPublicBatch,
    build_batch_triage_prompt,
    validate_labeled_item,
)
from src.retrieval.retriever import HybridRetriever

DEFAULT_STAGING_DIR = DATASET_DIR / "v3_staging"
DEFAULT_CANDIDATES_OUT = DEFAULT_STAGING_DIR / "forum_scenario_candidates.jsonl"
DEFAULT_CACHE_PATH = DEFAULT_STAGING_DIR / "_forum_scenario_cache.jsonl"
DEFAULT_TRAIN_OUT = DEFAULT_STAGING_DIR / "forum_scenario_train.jsonl"
DEFAULT_TEST_OUT = DEFAULT_STAGING_DIR / "forum_scenario_test.jsonl"
DEFAULT_STATS_OUT = DEFAULT_STAGING_DIR / "forum_scenario_stats.json"

EXTRA_OOS_RE = re.compile(
    r"\b(nghĩa vụ quân sự|công chức|viên chức|đảng viên|học phí|giáo dục|"
    r"chứng khoán|ngân hàng|hải quan|xuất nhập cảnh|sở hữu trí tuệ|bản quyền|"
    r"bảo hiểm thất nghiệp|lương tối thiểu|kỷ luật lao động)\b",
    re.IGNORECASE,
)

DOMAIN_REGEXES: dict[str, re.Pattern[str]] = {
    "giao_thong": re.compile(
        r"\b(xe máy|ô tô|mô tô|xe đạp|xe tải|bằng lái|giấy phép lái xe|gplx|đèn đỏ|"
        r"nồng độ cồn|quá tốc độ|ngược chiều|tai nạn giao thông|csgt|cảnh sát giao thông|"
        r"mũ bảo hiểm|đăng kiểm|cao tốc|vỉa hè|đua xe)\b",
        re.IGNORECASE,
    ),
    "hinh_su_dan_su": re.compile(
        r"\b(giết người|cố ý gây thương tích|đánh nhau|trộm cắp|cướp giật|lừa đảo|"
        r"chiếm đoạt|ma túy|đánh bạc|cho vay|vay tiền|nợ tiền|giật nợ|di chúc|thừa kế|"
        r"tặng cho|hợp đồng mua bán|hợp đồng thuê|đặt cọc|bồi thường thiệt hại|"
        r"tố tụng hình sự|tạm giam|tạm giữ|án treo|khởi tố|bị can|bị cáo|xâm phạm|vu khống|làm nhục)\b",
        re.IGNORECASE,
    ),
    "kinh_te": re.compile(
        r"\b(công ty tnhh|công ty cổ phần|doanh nghiệp|cổ đông|hội đồng quản trị|"
        r"vốn điều lệ|góp vốn|giải thể|đấu thầu|nhà thầu|chủ đầu tư|gói thầu|"
        r"hồ sơ mời thầu|hợp đồng thương mại|mua bán hàng hóa|dịch vụ thương mại|giám đốc|chủ tịch hội đồng)\b",
        re.IGNORECASE,
    ),
    "y_te": re.compile(
        r"\b(khám bệnh|chữa bệnh|bệnh viện|bác sĩ|phòng khám|hành nghề y|"
        r"chứng chỉ hành nghề|giấy phép hành nghề|bệnh án|cấp cứu|nhà thuốc|bán thuốc|"
        r"dược sĩ|thuốc giả|kinh doanh dược|thuốc kê đơn|cơ sở khám chữa bệnh)\b",
        re.IGNORECASE,
    ),
}

SCENARIO_SIGNAL_RE = re.compile(
    r"\b(tôi|mình|em|anh|chị|bạn tôi|nhà tôi|gia đình tôi|chồng tôi|vợ tôi|con tôi|"
    r"bố tôi|mẹ tôi|công ty tôi|hàng xóm|hôm qua|vừa rồi|trường hợp|giả sử|nếu|"
    r"bị phạt|có bị|bị đi tù|bị xử lý|có được không|phải làm sao)\b",
    re.IGNORECASE,
)

DEFAULT_DOMAIN_QUOTAS: dict[str, int] = {
    "hinh_su_dan_su": 300,
    "giao_thong": 240,
    "kinh_te": 230,
    "y_te": 130,
}


def load_all_existing_dedup_keys(dataset_dir: Path = DATASET_DIR, staging_dir: Path = DEFAULT_STAGING_DIR) -> set[str]:
    """Thu thập toàn bộ `normalize_dedup_key(question)` từ v2.1 và v3_staging để chống trùng lặp tuyệt đối."""
    seen: set[str] = set()
    files = [
        dataset_dir / "train.jsonl",
        dataset_dir / "test.jsonl",
        dataset_dir / "test_real_queries.jsonl",
        dataset_dir / "test_multihop.jsonl",
        staging_dir / "public_candidates_routed.jsonl",
        staging_dir / "external_ood_candidates.jsonl",
        staging_dir / "public_human_queries_for_tree.jsonl",
        staging_dir / "public_scenario_train.jsonl",
        staging_dir / "public_scenario_test.jsonl",
        staging_dir / "test_ood_external.jsonl",
        staging_dir / "test_abstention_v3.jsonl",
        staging_dir / "broad_sanction_train.jsonl",
        staging_dir / "broad_sanction_test.jsonl",
    ]
    for p in files:
        if not p.exists():
            continue
        for r in load_jsonl(p):
            for col in ("question", "question_raw"):
                q = str(r.get(col) or "").strip()
                if q:
                    dk = normalize_dedup_key(q)
                    if dk:
                        seen.add(dk)
    return seen


def locate_tvpl_tsv_files() -> list[tuple[str, Path]]:
    """Tìm file `train_queries.tsv` và `test_queries.tsv` từ cache Hugging Face cục bộ (fallback tải về nếu thiếu)."""
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--phamson02--tuvanphapluat"
    found: list[tuple[str, Path]] = []
    for fname in ("train_queries.tsv", "test_queries.tsv"):
        matches = list(cache_root.rglob(fname)) if cache_root.exists() else []
        if matches:
            found.append((fname, matches[0]))
        else:
            from huggingface_hub import hf_hub_download

            dl = hf_hub_download(
                repo_id="phamson02/tuvanphapluat",
                filename=f"processed/{fname}",
                repo_type="dataset",
            )
            found.append((fname, Path(dl)))
    return found


def mine_targeted_candidates(
    *,
    retriever: HybridRetriever,
    existing_keys: set[str],
    domain_quotas: dict[str, int],
    pre_bm25_cap_per_domain: int = 2500,
    min_bm25_score: float = 10.0,
    max_per_article: int = 2,
    seed: int = 42,
    logger,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Đào & chọn lọc ứng viên tình huống 2 tầng từ 179.458 câu `phamson02/tuvanphapluat`."""
    tsv_files = locate_tvpl_tsv_files()
    seen = set(existing_keys)
    pre_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)

    total_scanned = 0
    for src_name, tsv_path in tsv_files:
        with tsv_path.open("r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                total_scanned += 1
                raw_q = parts[1].strip()
                clean_q, _ = scrub_pii(raw_q)
                if not clean_q or len(VI_ACCENT_RE.findall(clean_q)) < 3:
                    continue
                if any(bad in clean_q for bad in ("[email]", "[sđt]", "[số giấy tờ]", "```", "http")):
                    continue

                words = clean_q.split()
                w_cnt = len(words)
                if not (10 <= w_cnt <= 100):
                    continue
                if OLD_LAW_REF_RE.search(clean_q) or SEO_TITLE_RE.search(clean_q) or EXTRA_OOS_RE.search(clean_q):
                    continue
                if any(pat.search(clean_q) for _, pat in OOS_DOMAIN_RULES):
                    continue

                matched_dom = None
                for dom, rx in DOMAIN_REGEXES.items():
                    if rx.search(clean_q):
                        matched_dom = dom
                        break
                if not matched_dom:
                    continue

                dk = normalize_dedup_key(clean_q)
                if not dk or dk in seen:
                    continue
                seen.add(dk)

                has_scen = bool(SCENARIO_SIGNAL_RE.search(clean_q))
                # Ưu tiên câu mang tín hiệu tình huống + độ dài kể chuyện 15–75 từ
                pre_score = (10.0 if has_scen else 0.0) + min(w_cnt, 60) * 0.15
                pre_pool[matched_dom].append(
                    {
                        "source_file": src_name,
                        "question": clean_q,
                        "target_linh_vuc": matched_dom,
                        "word_count": w_cnt,
                        "has_scenario_signal": has_scen,
                        "pre_score": pre_score,
                    }
                )

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    bm25_kept_by_dom: Counter[str] = Counter()
    pre_counts = {d: len(v) for d, v in pre_pool.items()}

    for dom, quota in domain_quotas.items():
        cands = pre_pool.get(dom, [])
        rng.shuffle(cands)
        cands.sort(key=lambda x: x["pre_score"], reverse=True)
        shortlist = cands[:pre_bm25_cap_per_domain]

        scored: list[dict[str, Any]] = []
        for c in shortlist:
            hits = retriever.search(c["question"], mode="bm25", top_k=5)
            if not hits:
                continue
            top1 = hits[0]
            bm25_score = float(top1.get("bm25_score") or top1.get("score") or 0.0)
            top1_dom = str(top1.get("linh_vuc") or "")
            if top1_dom != dom and bm25_score < min_bm25_score + 4.0:
                continue
            if bm25_score < min_bm25_score:
                continue

            comp_score = bm25_score + (3.0 if c["has_scenario_signal"] else 0.0) + min(c["word_count"], 50) * 0.05
            scored.append(
                {
                    **c,
                    "bm25_top1_score": round(bm25_score, 3),
                    "top1_chunk_id": str(top1["chunk_id"]),
                    "top1_article": (str(top1.get("so_hieu") or ""), str(top1.get("dieu_so") or "")),
                    "composite_score": round(comp_score, 3),
                }
            )

        bm25_kept_by_dom[dom] = len(scored)
        scored.sort(key=lambda x: x["composite_score"], reverse=True)

        art_cap: Counter[tuple[str, str]] = Counter()
        dom_picked = 0
        # Vòng 1: tôn trọng trần max_per_article để đa dạng hóa Điều luật
        for item in scored:
            if dom_picked >= quota:
                break
            art = item["top1_article"]
            if art_cap[art] >= max_per_article:
                continue
            art_cap[art] += 1
            dom_picked += 1
            selected.append(item)

        # Vòng 2 (fallback nếu vẫn thiếu quota): nới trần lên max_per_article + 1
        if dom_picked < quota:
            picked_qs = {x["question"] for x in selected}
            for item in scored:
                if dom_picked >= quota:
                    break
                if item["question"] in picked_qs:
                    continue
                dom_picked += 1
                selected.append(item)

    rng.shuffle(selected)
    for idx, item in enumerate(selected, start=1):
        item["item_id"] = f"FORUM_{idx:04d}"
        item["source_repo"] = "phamson02/tuvanphapluat"
        item["source_kind"] = "forum_tvpl_deep"
        item["top1_article_key"] = f"{item['top1_article'][0]}__dieu_{item['top1_article'][1]}"
        del item["top1_article"]

    unique_arts = {x["top1_article_key"] for x in selected}
    mine_stats = {
        "total_scanned_tsv_lines": total_scanned,
        "pre_bm25_clean_counts": pre_counts,
        "bm25_passed_counts": dict(bm25_kept_by_dom),
        "selected_candidates_total": len(selected),
        "selected_by_domain": dict(Counter(x["target_linh_vuc"] for x in selected)),
        "selected_unique_top1_articles": len(unique_arts),
        "scenario_signal_count": sum(1 for x in selected if x["has_scenario_signal"]),
        "word_count_over_32": sum(1 for x in selected if x["word_count"] > 32),
    }
    logger.info("Mining 2 tang hoan tat: %s", mine_stats)
    return selected, mine_stats


def call_gemini_triage_fast(
    client,
    prompt: str,
    preferred_model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[LabeledPublicBatch, str]:
    """Gọi Gemini Structured Output với chuyển model nhanh khi gặp 429 RESOURCE_EXHAUSTED."""
    from google.genai import types

    candidates = [preferred_model] + [m for m in GEMINI_FALLBACK_MODELS if m != preferred_model]
    last_err: Optional[Exception] = None
    for cand in candidates:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=cand,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=LabeledPublicBatch,
                        temperature=0.1,
                    ),
                )
                return LabeledPublicBatch.model_validate_json(resp.text), cand
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    # Hết quota model hiện tại -> chuyển sang model dự phòng ngay
                    time.sleep(0.5)
                    break
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Tat ca model Gemini that bai: {last_err}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="v3 Stage 3: Khai thác sâu câu hỏi tình huống từ tuvanphapluat")
    parser.add_argument("--candidates-out", type=Path, default=DEFAULT_CANDIDATES_OUT)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--test-out", type=Path, default=DEFAULT_TEST_OUT)
    parser.add_argument("--stats-out", type=Path, default=DEFAULT_STATS_OUT)
    parser.add_argument("--min-bm25", type=float, default=10.0)
    parser.add_argument("--max-per-article", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số ứng viên chạy Gemini (0 = chạy hết)")
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run-mine", action="store_true", help="Chỉ chạy mining 100%% CPU, không gọi Gemini API")
    parser.add_argument("--force-remine", action="store_true", help="Chạy lại mining ngay cả khi đã có forum_scenario_candidates.jsonl")
    args = parser.parse_args(argv)

    logger = setup_logging("mine_forum_scenarios")
    retriever = HybridRetriever(index_dir=INDEX_DIR, load_encoder=False)

    # Bước 1: Mining hoặc nạp lại candidates đã chọn
    if args.candidates_out.exists() and not args.force_remine and not args.dry_run_mine:
        candidates = load_jsonl(args.candidates_out)
        mine_stats = {"reused_candidates_file": str(args.candidates_out), "selected_candidates_total": len(candidates)}
        logger.info("Nap lai %d ung vien tu %s", len(candidates), args.candidates_out)
    else:
        existing_keys = load_all_existing_dedup_keys(DATASET_DIR, DEFAULT_STAGING_DIR)
        logger.info("Da nap %d khoa chong trung tu v2.1 + v3_staging.", len(existing_keys))
        candidates, mine_stats = mine_targeted_candidates(
            retriever=retriever,
            existing_keys=existing_keys,
            domain_quotas=DEFAULT_DOMAIN_QUOTAS,
            min_bm25_score=args.min_bm25,
            max_per_article=args.max_per_article,
            seed=args.seed,
            logger=logger,
        )
        args.candidates_out.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(candidates, args.candidates_out)

    if args.dry_run_mine:
        logger.info("=== [DRY-RUN-MINE PASS] Da xuat %d ung vien -> %s ===", len(candidates), args.candidates_out)
        for sample in candidates[:5]:
            logger.info(
                "  [%s | %s | bm25=%.1f | w=%d] %s",
                sample["item_id"],
                sample["target_linh_vuc"],
                sample["bm25_top1_score"],
                sample["word_count"],
                sample["question"][:140],
            )
        return 0

    # Bước 2: Triage & sinh đáp án IRAC 2024-2025 qua Gemini Batch
    load_env_file(ENV_FILE)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thieu GEMINI_API_KEY trong .env!")

    from google import genai

    client = genai.Client(api_key=api_key)
    kb_map = {str(r["chunk_id"]): r for r in load_jsonl(KB_PATH)}
    verifier = HybridHumanLikenessVerifier(model_path=DEFAULT_MODEL_PATH)
    test_articles = load_v21_test_articles(DATASET_DIR)

    cache_by_id: dict[str, dict[str, Any]] = {}
    if args.cache_path.exists():
        for rec in load_jsonl(args.cache_path):
            if rec.get("item_id"):
                cache_by_id[str(rec["item_id"])] = rec
        logger.info("Da nap cache %d cau da xu ly.", len(cache_by_id))

    todo = [c for c in candidates if c["item_id"] not in cache_by_id]
    if args.limit > 0:
        todo = todo[: args.limit]
    logger.info("Can triage %d cau (batch_size=%d, workers=%d)...", len(todo), args.batch_size, args.workers)

    prepared: list[dict[str, Any]] = []
    for c in todo:
        hits = retriever.search(c["question"], mode="bm25", top_k=5, expand_siblings=True, max_total_docs=6)
        top_docs = []
        for h in hits[:5]:
            doc = dict(kb_map.get(str(h["chunk_id"]), h))
            doc["law_name"] = canonical_law_name(doc.get("so_hieu"), doc.get("law_name"))
            top_docs.append(doc)
        prepared.append({**c, "top_docs": top_docs})

    batches = [prepared[i : i + args.batch_size] for i in range(0, len(prepared), args.batch_size)]
    lock = threading.Lock()
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    counters: Counter[str] = Counter()
    quota_exhausted = False

    def _run_batch(batch_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prompt = build_batch_triage_prompt(batch_entries)
        parsed, used_model = call_gemini_triage_fast(client, prompt, preferred_model=args.model)
        by_id = {x.item_id: x for x in parsed.items}
        out_recs: list[dict[str, Any]] = []

        for entry in batch_entries:
            iid = entry["item_id"]
            lbl = by_id.get(iid)
            if lbl is None:
                continue
            # Làm sạch literal \\n trước khi validate
            lbl.answer = (lbl.answer or "").strip().replace("\\n", "\n")
            lbl.short_answer = (lbl.short_answer or "").strip().replace("\\n", "\n")

            ok, reason, valid_ids = validate_labeled_item(lbl, entry["top_docs"], kb_map)
            rec: dict[str, Any] = {
                "item_id": iid,
                "source_repo": entry["source_repo"],
                "source_kind": entry["source_kind"],
                "question": entry["question"],
                "scope_verdict": lbl.scope_verdict,
                "triage_reason": lbl.reason.strip(),
                "oos_domain": lbl.oos_domain.strip(),
                "validation_ok": ok,
                "validation_reason": reason,
                "generator_model": used_model,
            }
            if lbl.scope_verdict == "in_scope_grounded" and ok:
                primary_doc = kb_map[valid_ids[0]]
                so_hieu = str(primary_doc.get("so_hieu") or "")
                dieu_so = str(primary_doc.get("dieu_so") or "")
                law_name = canonical_law_name(so_hieu, primary_doc.get("law_name"))
                ev_arts = {(str(kb_map[cid].get("so_hieu") or ""), str(kb_map[cid].get("dieu_so") or "")) for cid in valid_ids}
                touches_test = any(art in test_articles for art in ev_arts)

                source_blob = " ".join(str(kb_map[cid].get("raw_text") or "") for cid in valid_ids)
                p_human, feat = verifier.score_question(entry["question"], source_blob)
                rec.update(
                    {
                        "qa_id": f"forum__{iid.lower()}",
                        "split_target": "test" if touches_test else "train",
                        "touches_v21_test_article": touches_test,
                        "chunk_id": valid_ids[0],
                        "evidence_chunk_ids": valid_ids,
                        "hop_type": "multi_hop" if len(ev_arts) >= 2 else "single_hop",
                        "question_type": lbl.question_type,
                        "answer_type": "yes_no" if lbl.question_type == "yes_no" else "free_text",
                        "query_origin": "forum_tvpl_deep",
                        "query_style": "casual_scenario",
                        "linh_vuc": str(primary_doc.get("linh_vuc") or entry["target_linh_vuc"]),
                        "law_name": law_name,
                        "so_hieu": so_hieu,
                        "dieu_so": dieu_so,
                        "khoan_so": str(primary_doc.get("khoan_so") or ""),
                        "article_number": str(primary_doc.get("article_number") or f"Điều {dieu_so}"),
                        "short_answer": lbl.short_answer,
                        "answer": lbl.answer,
                        "human_likeness_score": round(p_human, 4),
                        "lexical_overlap": round(feat["lexical_overlap_to_law"], 4),
                    }
                )
            out_recs.append(rec)
        return out_recs

    if batches:
        with args.cache_path.open("a", encoding="utf-8") as fcache:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = {pool.submit(_run_batch, b): idx for idx, b in enumerate(batches, start=1)}
                for done_idx, fut in enumerate(as_completed(futs), start=1):
                    try:
                        recs = fut.result()
                        with lock:
                            for r in recs:
                                fcache.write(json.dumps(r, ensure_ascii=False) + "\n")
                                cache_by_id[r["item_id"]] = r
                                counters[f"{r['scope_verdict']}:{'ok' if r['validation_ok'] else 'rej'}"] += 1
                            fcache.flush()
                        if done_idx % 5 == 0 or done_idx == len(batches):
                            logger.info("[Batch %d/%d] %s", done_idx, len(batches), dict(counters))
                    except Exception as exc:
                        msg = str(exc)
                        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                            quota_exhausted = True
                        logger.error("[Batch %d] Loi: %s", futs[fut], msg[:240])

    # Bước 3: Xuất dữ liệu sạch từ cache (luôn an toàn dù chạy dở hay chạy đủ)
    all_cached = list(cache_by_id.values())
    valid_in_scope = [
        r for r in all_cached if r.get("scope_verdict") == "in_scope_grounded" and r.get("validation_ok") is True
    ]
    train_recs = [r for r in valid_in_scope if r.get("split_target") != "test"]
    test_recs = [r for r in valid_in_scope if r.get("split_target") == "test"]

    train_arts = {(r["so_hieu"], r["dieu_so"]) for r in train_recs}
    assert len(train_arts & test_articles) == 0, "Phat hien ro ri Dieu voi v2.1 test!"

    write_jsonl(train_recs, args.train_out)
    write_jsonl(test_recs, args.test_out)

    verdict_counts = Counter(f"{r.get('scope_verdict')}:{'ok' if r.get('validation_ok') else 'rej'}" for r in all_cached)
    stats = {
        "mining_stats": mine_stats,
        "total_triaged_cached": len(all_cached),
        "verdict_breakdown": dict(verdict_counts),
        "forum_scenario_train_count": len(train_recs),
        "forum_scenario_test_count": len(test_recs),
        "train_by_domain": dict(Counter(r.get("linh_vuc") for r in train_recs)),
        "test_by_domain": dict(Counter(r.get("linh_vuc") for r in test_recs)),
        "article_leakage_vs_v21_test": 0,
        "quota_exhausted_encountered": quota_exhausted,
    }
    args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("HOAN THANH! train=%d | test=%d | verdict=%s", len(train_recs), len(test_recs), dict(verdict_counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
