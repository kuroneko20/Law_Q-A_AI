"""
Dataset v3.0 — Phương án 2: Viết lại có chọn lọc các câu hỏi máy móc/lộ luật trong `v2.1 train.jsonl`
bằng Decision Tree `v3.0` + Gemini Batch (`10` câu/req), giữ nguyên 100% đáp án vàng (`answer`, `short_answer`, `evidence_chunk_ids`).

Tiêu chí chọn ứng viên (Phương án 2):
  1. `has_statute_ref >= 1` (lộ tên Nghị định / số Điều / Khoản trong câu hỏi)
  2. `bureaucratic_density >= 2` (đậm văn hành chính máy móc)
  3. `query_origin == 'synthetic'` AND `p_human < 0.25` AND `lexical_overlap_to_law >= 0.85`

Cổng kiểm định chống thoái hóa (Anti-Degradation Gate):
  - `7 <= word_count <= 65`, `has_statute_ref == 0`, `bureaucratic_density <= 1`
  - Cải thiện rõ rệt: `(p_new > p_old)` OR `(bỏ được statute_ref)` OR `(overlap giảm >= 0.12)`
  - Không trùng `normalize_dedup_key` với các câu còn lại trong `train.jsonl`.

Ví dụ sử dụng:
  python src/curation/refine_v21_mechanical_queries.py --dry-run-select
  python src/curation/refine_v21_mechanical_queries.py --batch-size 10 --workers 2
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, ENV_FILE, KB_PATH
from src.common.io_utils import load_env_file, load_jsonl, setup_logging, write_jsonl
from src.curation.crawl_public_queries import normalize_dedup_key
from src.curation.human_likeness_verifier import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MODEL_PATH,
    GEMINI_FALLBACK_MODELS,
    HybridHumanLikenessVerifier,
)

DEFAULT_STAGING_DIR = DATASET_DIR / "v3_staging"
DEFAULT_CACHE_PATH = DEFAULT_STAGING_DIR / "_v21_refine_cache.jsonl"
DEFAULT_OUT_PATH = DEFAULT_STAGING_DIR / "v21_refined_questions.jsonl"
DEFAULT_STATS_PATH = DEFAULT_STAGING_DIR / "v21_refine_stats.json"


class RefinedQueryItem(BaseModel):
    qa_id: str = Field(..., description="Mã qa_id khớp chính xác đầu vào.")
    rewritten_question: str = Field(
        ...,
        description=(
            "Câu hỏi viết lại tự nhiên như người dân Việt Nam hỏi đời thường (10–35 từ), "
            "giữ nguyên 100% ý hỏi & đối tượng để khớp với short_answer, tuyệt đối KHÔNG nhắc số Điều/Khoản/Nghị định/Bộ luật."
        ),
    )


class RefinedQueryBatch(BaseModel):
    items: list[RefinedQueryItem]


def select_mechanical_candidates(
    train_rows: list[dict[str, Any]],
    kb_map: dict[str, dict[str, Any]],
    verifier: HybridHumanLikenessVerifier,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Chọn các câu `v2.1 train` bị lỗi lộ luật/hành chính/chép luật cao để viết lại câu hỏi."""
    candidates: list[dict[str, Any]] = []
    all_existing_keys: set[str] = set()

    for r in train_rows:
        q = str(r.get("question") or "").strip()
        dk = normalize_dedup_key(q)
        if dk:
            all_existing_keys.add(dk)

        ev = r.get("evidence_chunk_ids") or ([r["chunk_id"]] if r.get("chunk_id") else [])
        law_txt = " ".join(str(kb_map.get(str(c), {}).get("raw_text") or "") for c in ev)
        p_old, f_old = verifier.score_question(q, law_txt)
        orig = str(r.get("query_origin") or "")

        reasons: list[str] = []
        if f_old["has_statute_ref"] >= 1:
            reasons.append("statute_ref")
        if f_old["bureaucratic_density"] >= 2:
            reasons.append("bureaucratic")
        if orig == "synthetic" and p_old < 0.25 and f_old["lexical_overlap_to_law"] >= 0.85:
            reasons.append("synthetic_high_overlap")

        if reasons:
            candidates.append(
                {
                    "qa_id": str(r["qa_id"]),
                    "question_type": str(r.get("question_type") or "statute_lookup"),
                    "short_answer": str(r.get("short_answer") or ""),
                    "question_old": q,
                    "query_origin": orig,
                    "law_txt": law_txt,
                    "p_old": round(p_old, 4),
                    "f_old": f_old,
                    "reasons": reasons,
                }
            )
    return candidates, all_existing_keys


def build_refine_prompt(batch: list[dict[str, Any]]) -> str:
    blocks = []
    for c in batch:
        blocks.append(
            f"- qa_id: `{c['qa_id']}` | type: `{c['question_type']}` | short_answer: `{c['short_answer']}`\n"
            f"  question_old: {c['question_old']}"
        )
    joined = "\n".join(blocks)
    return (
        "Bạn là chuyên gia biên tập ngôn ngữ pháp lý tự nhiên tiếng Việt. "
        "Hãy viết lại trường `question` cho MỖI mục dưới đây sang văn phong **người dân Việt Nam hỏi đời thường / tình huống ngắn** (10–35 từ).\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. GIỮ NGUYÊN 100% ý nghĩa pháp lý, chủ thể, hành vi và phạm vi câu hỏi gốc để câu trả lời cũ (`short_answer`) vẫn ĐÚNG TUYỆT ĐỐI.\n"
        "2. Nếu `type == 'yes_no'`, câu viết lại BẮT BUỘC vẫn là câu hỏi Có/Không khớp với `short_answer`.\n"
        "3. TUYỆT ĐỐI XÓA SẠCH mọi số Điều, Khoản, Nghị định, Bộ luật, Luật số (ví dụ xóa 'Nghị định 168/2024', 'Điều 5', 'theo quy định hiện hành', 'theo quy định của pháp luật').\n"
        "4. Diễn đạt lại các cụm từ hành chính cứng nhắc thành lời nói tự nhiên (ví dụ: 'người điều khiển phương tiện' -> 'người lái xe', 'bị áp dụng hình thức xử phạt' -> 'bị phạt sao', 'chậm thực hiện nghĩa vụ' -> 'trễ hạn').\n\n"
        f"Danh sách cần viết lại ({len(batch)} câu):\n{joined}"
    )


def call_gemini_refine_fast(
    client,
    prompt: str,
    preferred_model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[RefinedQueryBatch, str]:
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
                        response_schema=RefinedQueryBatch,
                        temperature=0.3,
                    ),
                )
                return RefinedQueryBatch.model_validate_json(resp.text), cand
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    time.sleep(0.5)
                    break
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Tat ca model Gemini that bai: {last_err}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chặng 2C/3 Phương án 2: Viết lại các câu máy móc trong v2.1 train")
    parser.add_argument("--train-file", type=Path, default=DATASET_DIR / "train.jsonl")
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--stats-path", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--dry-run-select", action="store_true")
    args = parser.parse_args(argv)

    logger = setup_logging("refine_v21_mechanical")
    train_rows = load_jsonl(args.train_file)
    kb_map = {str(r["chunk_id"]): r for r in load_jsonl(KB_PATH)}
    verifier = HybridHumanLikenessVerifier(model_path=DEFAULT_MODEL_PATH)

    candidates, all_existing_keys = select_mechanical_candidates(train_rows, kb_map, verifier)
    reason_cnt = Counter(rs for c in candidates for rs in c["reasons"])
    logger.info("Da chon %d/%d cau may moc/lo luat | reasons=%s", len(candidates), len(train_rows), dict(reason_cnt))

    if args.dry_run_select:
        for ex in candidates[:5]:
            logger.info("  [%s | %s | p=%.3f] %s", ex["qa_id"], ex["reasons"], ex["p_old"], ex["question_old"])
        return 0

    load_env_file(ENV_FILE)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thieu GEMINI_API_KEY trong .env!")

    from google import genai

    client = genai.Client(api_key=api_key)

    cache_by_qid: dict[str, dict[str, Any]] = {}
    if args.cache_path.exists():
        for rec in load_jsonl(args.cache_path):
            if rec.get("qa_id"):
                cache_by_qid[str(rec["qa_id"])] = rec
        logger.info("Da nap cache %d cau da xu ly.", len(cache_by_qid))

    todo = [c for c in candidates if c["qa_id"] not in cache_by_qid]
    if args.limit > 0:
        todo = todo[: args.limit]
    logger.info("Can viet lai %d cau (batch=%d, workers=%d)...", len(todo), args.batch_size, args.workers)

    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    lock = threading.Lock()
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    counters: Counter[str] = Counter()
    quota_exhausted = False

    def _run_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prompt = build_refine_prompt(batch)
        parsed, used_model = call_gemini_refine_fast(client, prompt, preferred_model=args.model)
        by_id = {x.qa_id: x.rewritten_question for x in parsed.items}
        out: list[dict[str, Any]] = []

        for c in batch:
            qid = c["qa_id"]
            new_q = str(by_id.get(qid) or "").replace("\\n", " ").strip()
            if not new_q:
                counters["rej_empty"] += 1
                continue

            w_cnt = len(new_q.split())
            p_new, f_new = verifier.score_question(new_q, c["law_txt"])
            dk_new = normalize_dedup_key(new_q)

            improved = (
                (p_new > c["p_old"])
                or (c["f_old"]["has_statute_ref"] >= 1 and f_new["has_statute_ref"] == 0)
                or (f_new["lexical_overlap_to_law"] <= c["f_old"]["lexical_overlap_to_law"] - 0.12)
            )
            accepted = (
                (7 <= w_cnt <= 65)
                and (f_new["has_statute_ref"] == 0)
                and (f_new["bureaucratic_density"] <= 1)
                and improved
                and bool(dk_new)
            )

            with lock:
                if accepted and dk_new in all_existing_keys and dk_new != normalize_dedup_key(c["question_old"]):
                    accepted = False
                    counters["rej_dup"] += 1
                elif accepted:
                    all_existing_keys.add(dk_new)
                    counters["accepted"] += 1
                else:
                    counters["rej_gate"] += 1

            out.append(
                {
                    "qa_id": qid,
                    "accepted": accepted,
                    "question_old": c["question_old"],
                    "question_new": new_q,
                    "p_old": c["p_old"],
                    "p_new": round(p_new, 4),
                    "ov_old": round(c["f_old"]["lexical_overlap_to_law"], 4),
                    "ov_new": round(f_new["lexical_overlap_to_law"], 4),
                    "statute_old": int(c["f_old"]["has_statute_ref"]),
                    "statute_new": int(f_new["has_statute_ref"]),
                    "reasons": c["reasons"],
                    "generator_model": used_model,
                }
            )
        return out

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
                                cache_by_qid[r["qa_id"]] = r
                            fcache.flush()
                        if done_idx % 10 == 0 or done_idx == len(batches):
                            logger.info("[Batch %d/%d] %s", done_idx, len(batches), dict(counters))
                    except Exception as exc:
                        msg = str(exc)
                        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                            quota_exhausted = True
                        logger.error("[Batch %d] Loi: %s", futs[fut], msg[:240])

    accepted_recs = [r for r in cache_by_qid.values() if r.get("accepted") is True]
    write_jsonl(accepted_recs, args.out_path)

    stats = {
        "candidates_selected": len(candidates),
        "reason_breakdown": dict(reason_cnt),
        "cached_processed": len(cache_by_qid),
        "accepted_count": len(accepted_recs),
        "acceptance_rate_pct": round(100.0 * len(accepted_recs) / max(1, len(cache_by_qid)), 2),
        "mean_p_old_accepted": round(sum(r["p_old"] for r in accepted_recs) / max(1, len(accepted_recs)), 4),
        "mean_p_new_accepted": round(sum(r["p_new"] for r in accepted_recs) / max(1, len(accepted_recs)), 4),
        "mean_ov_old_accepted": round(sum(r["ov_old"] for r in accepted_recs) / max(1, len(accepted_recs)), 4),
        "mean_ov_new_accepted": round(sum(r["ov_new"] for r in accepted_recs) / max(1, len(accepted_recs)), 4),
        "quota_exhausted_encountered": quota_exhausted,
    }
    args.stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("HOAN THANH! %s", json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
