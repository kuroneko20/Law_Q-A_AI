"""
Dataset v3.0 — Chặng 1 (Option 4): Sinh dữ liệu Câu hỏi Khái quát & Tổng hợp Chế tài Toàn Điều (`broad_sanction_inquiry`).

Giải quyết nút thắt thực tế phát hiện ở Stage 8:
- Người dân hỏi ngắn, khái quát hậu quả ("Giết người bị gì?", "Vượt đèn đỏ bị phạt những gì?",
  "Lừa đảo chiếm đoạt tài sản xử lý sao?") thay vì chỉ định rõ Khoản 1 hay Khoản 2.
- Script gom nhóm `legal_kb.jsonl` theo cấp **Toàn Điều `(so_hieu, dieu_so)`** cho các Điều có chế tài
  (ưu tiên 220 Điều chế tài đa khoản + các Điều trọng điểm BLHS 2015 & NĐ 168/2024/NĐ-CP),
  sinh câu hỏi đời thường đã kiểm định qua `HybridHumanLikenessVerifier` (Option 1),
  tổng hợp câu trả lời IRAC đầy đủ mọi loại chế tài (phạt tiền, mọi khung phạt tù, hình phạt bổ sung)
  và kiểm định Numeric Grounding 100% đối chiếu `legal_kb.jsonl`.

Cam kết 0% Leakage:
- Giữ nguyên tuyệt đối bảng chia Điều Train/Test của Baseline Gốc `v2.1`.
- Xuất riêng vào `data/dataset/v3_staging/broad_sanction_{train,test}.jsonl` (không ghi đè v2.1).

Ví dụ sử dụng:
  # Chạy thử 6 Điều đầu để kiểm tra chất lượng
  python src/curation/generate_broad_sanctions.py --limit 6

  # Chạy toàn bộ các Điều chế tài mục tiêu (hỗ trợ checkpoint/resume tự động)
  python src/curation/generate_broad_sanctions.py --workers 2
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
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
from src.common.text_utils import canonical_law_name
from src.curation.human_likeness_verifier import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MODEL_PATH,
    GEMINI_FALLBACK_MODELS,
    HybridHumanLikenessVerifier,
)
from src.eval.evaluate import (
    extract_money_values_vnd,
    extract_prison_durations,
    has_irac_3_parts,
)

DEFAULT_STAGING_DIR = DATASET_DIR / "v3_staging"
DEFAULT_CACHE_PATH = DEFAULT_STAGING_DIR / "_broad_sanction_cache.jsonl"
DEFAULT_TRAIN_OUT = DEFAULT_STAGING_DIR / "broad_sanction_train.jsonl"
DEFAULT_TEST_OUT = DEFAULT_STAGING_DIR / "broad_sanction_test.jsonl"
DEFAULT_STATS_OUT = DEFAULT_STAGING_DIR / "broad_sanction_stats.json"


class BroadSanctionItem(BaseModel):
    question: str = Field(
        ...,
        description="Câu hỏi ngắn gọn, tự nhiên kiểu người dân hỏi khái quát hậu quả/chế tài (7–22 từ, không nhắc số Điều/Khoản, không dùng từ hành chính máy móc).",
    )
    short_answer: str = Field(
        ...,
        description="Tóm tắt ngắn gọn đầy đủ các loại chế tài chính & bổ sung áp dụng cho toàn Điều (VD: Phạt tù từ 01 đến 20 năm, chung thân hoặc tử hình; phạt bổ sung cấm hành nghề 01-05 năm).",
    )
    answer: str = Field(
        ...,
        description="Câu trả lời chuẩn 3 phần IRAC (**Kết luận:** ... \\n**Căn cứ pháp lý:** ... \\n**Giải thích:** ...) tổng hợp đầy đủ các khung phạt tiền, phạt tù và hình phạt bổ sung từ tất cả các Khoản chế tài.",
    )


class BroadSanctionBatch(BaseModel):
    items: list[BroadSanctionItem] = Field(..., min_length=1, max_length=2)


def load_v21_test_articles(dataset_dir: Path = DATASET_DIR) -> set[tuple[str, str]]:
    """Đọc toàn bộ cặp `(so_hieu, dieu_so)` thuộc các tập test đóng băng v2.1 để bảo toàn 0% leakage."""
    test_arts: set[tuple[str, str]] = set()
    for fname in ("test.jsonl", "test_real_queries.jsonl", "test_multihop.jsonl"):
        p = dataset_dir / fname
        if not p.exists():
            continue
        for r in load_jsonl(p):
            sh = str(r.get("so_hieu") or "").strip()
            ds = str(r.get("dieu_so") or "").strip()
            if sh and ds:
                test_arts.add((sh, ds))
    return test_arts


def collect_sanction_articles(
    kb_path: Path = KB_PATH,
    *,
    include_single_clause_priority: bool = True,
) -> list[dict[str, Any]]:
    """
    Gom nhóm các Điều có chế tài trong `legal_kb.jsonl`:
    - Luôn lấy toàn bộ Điều chế tài đa khoản (`>= 2` chunks có chế tài hoặc `>= 2` chunks tổng với ít nhất 1 chunk chế tài).
    - Tùy chọn lấy thêm các Điều chế tài 1 khoản thuộc BLHS (`100/2015/QH13`) và NĐ `168/2024/NĐ-CP`.
    """
    kb = load_jsonl(kb_path)
    by_art: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in kb:
        sh = str(r.get("so_hieu") or "").strip()
        ds = str(r.get("dieu_so") or "").strip()
        if sh and ds:
            by_art[(sh, ds)].append(r)

    def _clause_sort_key(c: dict) -> tuple[int, str]:
        ks = str(c.get("khoan_so") or "").strip()
        m = re.match(r"(\d+)", ks)
        return (int(m.group(1)) if m else 999, str(c.get("chunk_id") or ""))

    groups: list[dict[str, Any]] = []
    for (sh, ds), chunks in sorted(by_art.items()):
        chunks_sorted = sorted(chunks, key=_clause_sort_key)
        pen_chunks = [
            c
            for c in chunks_sorted
            if (c.get("fine_range") or "").strip()
            or (c.get("prison_range") or "").strip()
            or (c.get("additional_penalty") or "").strip()
            or bool(c.get("has_penalty"))
        ]
        if not pen_chunks:
            continue

        is_multi = len(chunks_sorted) >= 2
        is_priority_single = include_single_clause_priority and sh in ("100/2015/QH13", "168/2024/NĐ-CP")
        if not (is_multi or is_priority_single):
            continue

        # Chọn tối đa 6 Khoản chế tài cốt lõi để giữ gọn ngân sách token RAFT <= 4096
        selected = pen_chunks[:6] if len(pen_chunks) > 6 else pen_chunks
        law_name = canonical_law_name(sh, selected[0].get("law_name"))
        groups.append(
            {
                "article_key": f"{sh}__dieu_{ds}",
                "so_hieu": sh,
                "dieu_so": ds,
                "law_name": law_name,
                "linh_vuc": str(selected[0].get("linh_vuc") or ""),
                "chunks": selected,
                "all_chunk_count": len(chunks_sorted),
                "penalty_chunk_count": len(pen_chunks),
            }
        )
    return groups


def build_article_prompt(group: dict[str, Any], num_questions: int = 1) -> tuple[str, str]:
    """Dựng prompt đầu vào cho Gemini từ toàn bộ các Khoản chế tài của 1 Điều luật."""
    law_name = group["law_name"]
    dieu_so = group["dieu_so"]
    clause_blocks: list[str] = []
    raw_blob_parts: list[str] = []

    for c in group["chunks"]:
        art_num = str(c.get("article_number") or f"Điều {dieu_so}")
        fine = str(c.get("fine_range") or "").strip()
        prison = str(c.get("prison_range") or "").strip()
        add_p = str(c.get("additional_penalty") or "").strip()
        pen_line = " | ".join(
            x
            for x in (
                f"Phạt tiền: {fine}" if fine else "",
                f"Phạt tù: {prison}" if prison else "",
                f"Hình phạt bổ sung: {add_p}" if add_p else "",
            )
            if x
        )
        raw_txt = str(c.get("raw_text") or "").strip()[:1400]
        raw_blob_parts.append(f"{raw_txt} {fine} {prison} {add_p}")
        clause_blocks.append(f"- {art_num} ({pen_line or 'quy định chế tài'}):\n  {raw_txt}")

    joined_clauses = "\n".join(clause_blocks)
    prompt = (
        f"Bạn là chuyên gia pháp lý Việt Nam. Hãy tạo đúng {num_questions} mẫu Hỏi–Đáp dạng "
        f"**câu hỏi khái quát toàn Điều (broad_sanction_inquiry)** dựa 100% vào văn bản gốc dưới đây.\n\n"
        f"Văn bản: {law_name} — Điều {dieu_so}\n"
        f"Các Khoản chế tài của Điều {dieu_so}:\n{joined_clauses}\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. `question`: Phải cực kỳ TỰ NHIÊN như người dân Việt Nam hỏi đời thường (7–20 từ), hỏi thẳng hậu quả/chế tài chung "
        "(ví dụ: 'Giết người bị xử lý sao?', 'Vượt đèn đỏ bằng xe máy bị phạt những gì?', 'Tội lừa đảo bị gì?'). "
        "TUYỆT ĐỐI KHÔNG nhắc số Điều/Khoản, KHÔNG dùng các cụm hành chính như 'theo quy định của pháp luật', 'hành vi vi phạm', 'trách nhiệm pháp lý'.\n"
        "2. `answer`: Bắt buộc đúng bố cục 3 phần IRAC:\n"
        "   **Kết luận:** Nêu ĐẦY ĐỦ các loại chế tài áp dụng của cả Điều (phạt tiền thấp nhất–cao nhất, phạt tù thấp nhất–cao nhất/chung thân/tử hình, hình phạt bổ sung nếu có).\n"
        f"   **Căn cứ pháp lý:** Trích chính xác Điều {dieu_so} (liệt kê các Khoản liên quan), {law_name}.\n"
        "   **Giải thích:** Tóm tắt ngắn gọn từng khung hình phạt theo mức độ/tình tiết từ các Khoản được cung cấp; "
        "MỌI con số tiền phạt và thời hạn tù PHẢI khớp nguyên bản 100% với văn bản gốc ở trên, tuyệt đối không tự suy diễn.\n"
        "3. `short_answer`: 1 câu ngắn tóm tắt đủ các chế tài chính & bổ sung."
    )
    return prompt, "\n".join(raw_blob_parts)


def verify_numeric_grounding(answer: str, source_blob: str) -> tuple[bool, str]:
    """Kiểm định 100% con số tiền phạt & thời hạn tù trong câu trả lời đều tồn tại trong văn bản nguồn."""
    src_money = extract_money_values_vnd(source_blob)
    pred_money = extract_money_values_vnd(answer)
    if pred_money and not pred_money.issubset(src_money):
        extra = pred_money - src_money
        return False, f"money_hallucination:{sorted(extra)}"

    src_prison = extract_prison_durations(source_blob)
    pred_prison = extract_prison_durations(answer)
    if pred_prison and not pred_prison.issubset(src_prison):
        extra_p = pred_prison - src_prison
        return False, f"prison_hallucination:{sorted(extra_p)}"

    if not pred_money and not pred_prison and (src_money or src_prison):
        return False, "missing_numeric_sanction"
    return True, "ok"


def call_gemini_broad(
    client,
    prompt: str,
    preferred_model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[BroadSanctionBatch, str]:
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
                        response_schema=BroadSanctionBatch,
                        temperature=0.25,
                    ),
                )
                return BroadSanctionBatch.model_validate_json(resp.text), cand
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Tat ca model Gemini that bai: {last_err}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Dataset v3.0 — Sinh dữ liệu broad_sanction_inquiry (Option 4)")
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số Điều để chạy thử (0 = chạy hết)")
    parser.add_argument("--workers", type=int, default=2, help="Số luồng gọi API song song")
    parser.add_argument("--use-critic", action="store_true", help="Bật Tầng 2 Critic Agent sửa câu chưa đạt ngưỡng Decision Tree")
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--test-out", type=Path, default=DEFAULT_TEST_OUT)
    parser.add_argument("--stats-out", type=Path, default=DEFAULT_STATS_OUT)
    args = parser.parse_args(argv)

    logger = setup_logging("generate_broad_sanctions")
    load_env_file(ENV_FILE)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thieu GEMINI_API_KEY trong .env!")

    from google import genai

    client = genai.Client(api_key=api_key)
    verifier = HybridHumanLikenessVerifier(model_path=DEFAULT_MODEL_PATH, pass_threshold=0.65, gemini_model=args.model)

    groups = collect_sanction_articles(KB_PATH)
    test_articles = load_v21_test_articles(DATASET_DIR)
    logger.info("Tong %d Dieu che tai muc tieu | v2.1 test_articles=%d", len(groups), len(test_articles))

    # Resume từ cache nếu đã chạy dở
    cached_by_key: dict[str, list[dict]] = defaultdict(list)
    if args.cache_path.exists():
        for rec in load_jsonl(args.cache_path):
            cached_by_key[str(rec["article_key"])].append(rec)
        logger.info("Da nap cache %d Dieu da xu ly truoc do.", len(cached_by_key))

    todo = [g for g in groups if g["article_key"] not in cached_by_key]
    if args.limit > 0:
        todo = todo[: args.limit]
    logger.info("Se sinh cho %d Dieu (workers=%d, use_critic=%s)...", len(todo), args.workers, args.use_critic)

    lock = threading.Lock()
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    generated_ok = 0
    rejected_numeric = 0

    def _process_one(g: dict[str, Any]) -> list[dict]:
        # Điều đa khoản trong NĐ 168 hoặc BLHS sinh 1 câu khái quát chất lượng cao (ưu tiên gọn & sạch)
        prompt, source_blob = build_article_prompt(g, num_questions=1)
        batch, used_model = call_gemini_broad(client, prompt, preferred_model=args.model)

        is_test_art = (g["so_hieu"], g["dieu_so"]) in test_articles
        ev_ids = [str(c["chunk_id"]) for c in g["chunks"]]
        results: list[dict] = []

        for idx, item in enumerate(batch.items, start=1):
            ans = item.answer.strip().replace("\\n", "\n")
            if not has_irac_3_parts(ans):
                continue
            num_ok, num_reason = verify_numeric_grounding(ans, source_blob)
            if not num_ok:
                with lock:
                    nonlocal rejected_numeric
                    rejected_numeric += 1
                logger.warning("[%s] Bo qua do loi numeric grounding: %s", g["article_key"], num_reason)
                continue

            ver = verifier.verify_and_refine(
                item.question.strip(),
                law_text=source_blob,
                use_critic=args.use_critic,
                max_rounds=2,
            )
            final_q = ver["question"]
            clause_list = ", ".join(
                f"Khoản {c['khoan_so']}" for c in g["chunks"] if str(c.get("khoan_so") or "").strip()
            )
            art_label = f"Điều {g['dieu_so']} ({clause_list})" if clause_list else f"Điều {g['dieu_so']}"
            qa_id = f"broad__{g['chunks'][0]['chunk_id'].split('__')[0]}__dieu_{g['dieu_so']}__{idx}"

            results.append(
                {
                    "qa_id": qa_id,
                    "article_key": g["article_key"],
                    "split_target": "test" if is_test_art else "train",
                    "chunk_id": ev_ids[0],
                    "evidence_chunk_ids": ev_ids,
                    "hop_type": "broad_article",
                    "question_type": "broad_sanction_inquiry",
                    "answer_type": "free_text",
                    "query_origin": "broad_sanction_v3",
                    "query_style": "short_colloquial",
                    "linh_vuc": g["linh_vuc"],
                    "law_name": g["law_name"],
                    "so_hieu": g["so_hieu"],
                    "dieu_so": g["dieu_so"],
                    "khoan_so": "",
                    "article_number": art_label,
                    "question": final_q,
                    "short_answer": item.short_answer.strip(),
                    "answer": ans,
                    "human_likeness_score": ver["p_human"],
                    "human_verifier_tier": ver["tier_used"],
                    "lexical_overlap": ver["features"]["lexical_overlap_to_law"],
                    "generator_model": used_model,
                }
            )
        return results

    with args.cache_path.open("a", encoding="utf-8") as fcache:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_process_one, g): g for g in todo}
            for i, fut in enumerate(as_completed(futs), start=1):
                g = futs[fut]
                try:
                    recs = fut.result()
                    with lock:
                        for rec in recs:
                            fcache.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cached_by_key[rec["article_key"]].append(rec)
                            generated_ok += 1
                        fcache.flush()
                    if i % 10 == 0 or i == len(todo):
                        logger.info("[%d/%d] Generated OK=%d | Rejected numeric=%d", i, len(todo), generated_ok, rejected_numeric)
                except Exception as exc:
                    logger.error("[%s] Loi sinh mau: %s", g["article_key"], exc)

    # Xuất 2 tập tách biệt train/test theo đúng bảng Điều v2.1 (0% leakage)
    all_recs = [rec for lst in cached_by_key.values() for rec in lst]
    train_recs = [r for r in all_recs if r.get("split_target") != "test"]
    test_recs = [r for r in all_recs if r.get("split_target") == "test"]

    # Kiểm tra lại 0% giao nhau Điều giữa train_recs và test_recs
    tr_arts = {(r["so_hieu"], r["dieu_so"]) for r in train_recs}
    te_arts = {(r["so_hieu"], r["dieu_so"]) for r in test_recs}
    assert len(tr_arts & te_arts) == 0, "Phat hien ro ri Dieu giua broad_sanction train va test!"

    write_jsonl(train_recs, args.train_out)
    write_jsonl(test_recs, args.test_out)

    mean_p = round(sum(float(r.get("human_likeness_score") or 0.0) for r in all_recs) / max(1, len(all_recs)), 4)
    mean_ov = round(sum(float(r.get("lexical_overlap") or 0.0) for r in all_recs) / max(1, len(all_recs)), 4)
    stats = {
        "total_samples": len(all_recs),
        "train_samples": len(train_recs),
        "test_samples": len(test_recs),
        "train_unique_articles": len(tr_arts),
        "test_unique_articles": len(te_arts),
        "article_leakage_count": 0,
        "rejected_numeric_grounding": rejected_numeric,
        "mean_human_likeness_score": mean_p,
        "mean_lexical_overlap": mean_ov,
    }
    args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("HOAN THANH! %s", stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
