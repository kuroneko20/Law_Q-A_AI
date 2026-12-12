"""
Dataset v3.0 — Chặng 2B (Option 3 & Option 2): Triage, Gán nhãn Evidence & Tái sinh Đáp án IRAC 2024-2025
cho Câu hỏi Công khai (`public_candidates_routed.jsonl` & `external_ood_candidates.jsonl`).

Quy trình xử lý an toàn & tái lập 100%:
  1. Nạp các ứng viên `in_scope_candidate` từ Chặng 2A (365 TVPL + 289 Zalo/ALQAC).
  2. Truy xuất Top-5 BM25 (+ Sibling-Clause Expansion cho câu khái quát) từ `legal_kb.jsonl` (11 bộ luật 2024-2025).
  3. Gọi Gemini Structured Output theo micro-batch (3 câu/req, bộ 4 model dự án) để phân loại:
     - `in_scope_grounded`: Ít nhất 1 đoạn trong Top-5 trả lời TRỰC TIẾP & ĐẦY ĐỦ câu hỏi -> trích `matched_chunk_ids`,
       gán `question_type`, `short_answer`, và viết câu trả lời chuẩn 3 phần IRAC 100% theo luật 2024-2025.
     - `out_of_scope`: Thuộc văn bản/lĩnh vực ngoài 11 bộ luật -> chuyển vào kho `test_abstention_v3.jsonl`.
     - `insufficient_context`: Có vẻ thuộc 11 bộ luật nhưng Top-5 chưa tìm trúng điều luật -> bỏ qua (không tạo nhiễu).
  4. Hậu kiểm CPU tuyệt đối:
     - `matched_chunk_ids` khác rỗng & là tập con của Top-5 vừa cấp (chống bịa chunk_id).
     - `has_irac_3_parts(answer) == True`.
     - `verify_numeric_grounding(answer, source_blob) == True` (100% số tiền/án tù khớp `legal_kb.jsonl`).
     - Chấm điểm `human_likeness_score` qua Decision Tree `v3.0` (`n=501`).
  5. Bảo toàn 0% Leakage theo đúng bảng Điều `v2.1`:
     - Nguồn TVPL (`community_tvpl`): Điều thuộc `test` v2.1 -> `public_scenario_test.jsonl`;
       Điều thuộc `train` v2.1 -> `public_scenario_train.jsonl`.
     - Nguồn Zalo/ALQAC (`ood_*`): Giữ tách biệt 100% tại `test_ood_external.jsonl` (KHÔNG đưa vào train).
     - Gộp 30 câu `abstention_template.csv` + các câu `out_of_scope` thực tế (cân bằng lĩnh vực) -> `test_abstention_v3.jsonl`.

Ví dụ sử dụng:
  # Chạy thử 12 câu đầu (6 community + 6 OOD) để kiểm tra chất lượng
  python src/curation/label_public_queries.py --limit 12

  # Chạy toàn bộ với checkpoint/resume tự động
  python src/curation/label_public_queries.py --workers 2
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, ENV_FILE, INDEX_DIR, KB_PATH
from src.common.io_utils import load_env_file, load_jsonl, setup_logging, write_jsonl
from src.common.text_utils import canonical_law_name
from src.curation.crawl_public_queries import normalize_dedup_key
from src.curation.generate_broad_sanctions import (
    load_v21_test_articles,
    verify_numeric_grounding,
)
from src.curation.human_likeness_verifier import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MODEL_PATH,
    GEMINI_FALLBACK_MODELS,
    HybridHumanLikenessVerifier,
)
from src.eval.evaluate import has_irac_3_parts
from src.retrieval.retriever import HybridRetriever

DEFAULT_STAGING_DIR = DATASET_DIR / "v3_staging"
DEFAULT_COMMUNITY_IN = DEFAULT_STAGING_DIR / "public_candidates_routed.jsonl"
DEFAULT_OOD_IN = DEFAULT_STAGING_DIR / "external_ood_candidates.jsonl"
DEFAULT_ABSTENTION_CSV = BASE_DIR / "data" / "human_review" / "abstention_template.csv"

DEFAULT_CACHE_PATH = DEFAULT_STAGING_DIR / "_public_label_cache.jsonl"
DEFAULT_SCENARIO_TRAIN_OUT = DEFAULT_STAGING_DIR / "public_scenario_train.jsonl"
DEFAULT_SCENARIO_TEST_OUT = DEFAULT_STAGING_DIR / "public_scenario_test.jsonl"
DEFAULT_OOD_TEST_OUT = DEFAULT_STAGING_DIR / "test_ood_external.jsonl"
DEFAULT_ABSTENTION_V3_OUT = DEFAULT_STAGING_DIR / "test_abstention_v3.jsonl"
DEFAULT_STATS_OUT = DEFAULT_STAGING_DIR / "public_labeling_stats.json"


class LabeledPublicItem(BaseModel):
    item_id: str = Field(..., description="Mã item_id khớp chính xác đầu vào (ví dụ: PUB_0001).")
    scope_verdict: Literal["in_scope_grounded", "out_of_scope", "insufficient_context"] = Field(
        ...,
        description=(
            "'in_scope_grounded' CHỈ khi ít nhất 1 đoạn trong Top-5 trả lời TRỰC TIẾP và ĐẦY ĐỦ câu hỏi; "
            "'out_of_scope' nếu câu hỏi thuộc văn bản/lĩnh vực ngoài 11 bộ luật (vd đất đai, lao động, thuế, giáo dục, chứng khoán, hôn nhân, BHXH, hành chính khác); "
            "'insufficient_context' nếu câu hỏi thuộc 11 bộ luật nhưng Top-5 chưa chứa đúng điều khoản cần thiết."
        ),
    )
    reason: str = Field(..., description="Lý do ngắn gọn 1 câu cho quyết định scope_verdict.")
    oos_domain: str = Field(
        default="",
        description="Nếu `out_of_scope`, ghi ngắn lĩnh vực (vd: lao_dong, dat_dai, hon_nhan, thue, bhxh, giao_duc, chung_khoan, hanh_chinh_khac).",
    )
    matched_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Nếu `in_scope_grounded`, liệt kê 1-3 `chunk_id` CHÍNH XÁC từ danh sách ứng viên Top-5 đã cung cấp.",
    )
    question_type: Literal["yes_no", "fine_inquiry", "prison_inquiry", "statute_lookup", "broad_sanction_inquiry"] = Field(
        default="statute_lookup",
        description="Phân loại câu hỏi theo taxonomy chuẩn của dự án.",
    )
    short_answer: str = Field(
        default="",
        description="Nếu `in_scope_grounded`: với `yes_no` bắt buộc ghi đúng 'Có' hoặc 'Không'; loại khác ghi 1 câu trả lời trực diện ngắn gọn.",
    )
    answer: str = Field(
        default="",
        description=(
            "Nếu `in_scope_grounded`, viết câu trả lời chuẩn 3 phần IRAC:\n"
            "**Kết luận:** ...\n**Căn cứ pháp lý:** ...\n**Giải thích:** ...\n"
            "Dựa 100% vào văn bản 2024-2025 trong Top-5, tuyệt đối không bịa số phạt hay trích điều ngoài Top-5."
        ),
    )


class LabeledPublicBatch(BaseModel):
    items: list[LabeledPublicItem]


def build_batch_triage_prompt(batch_entries: list[dict[str, Any]]) -> str:
    """Dựng prompt micro-batch (3 câu) kèm Top-5 đoạn luật gốc từ 11 bộ luật 2024-2025."""
    blocks: list[str] = []
    for entry in batch_entries:
        cand_lines: list[str] = []
        for idx, doc in enumerate(entry["top_docs"], start=1):
            cid = doc["chunk_id"]
            law = doc["law_name"]
            art = doc.get("article_number") or f"Điều {doc.get('dieu_so', '')}"
            raw = str(doc.get("raw_text") or "").strip()[:950]
            cand_lines.append(f"    ({idx}) chunk_id={cid} | {law} — {art}\n        {raw}")
        blocks.append(
            f"### ITEM `{entry['item_id']}`\n"
            f"- Câu hỏi công khai: {entry['question']}\n"
            f"- Top ứng viên từ 11 bộ luật 2024-2025:\n" + "\n".join(cand_lines)
        )

    joined = "\n\n".join(blocks)
    return (
        "Bạn là chuyên gia thẩm định pháp luật Việt Nam cực kỳ chặt chẽ. "
        "Hệ thống CHỈ quản lý 11 bộ luật hiện hành (BLHS 2015, BLTTHS 2015, BLDS 2015, "
        "Luật TTATGTĐB 2024, Luật Đường bộ 2024, NĐ 168/2024/NĐ-CP, Luật Doanh nghiệp 2020, "
        "Luật Thương mại 2005, Luật Đầu tư 2025, Luật Khám bệnh chữa bệnh 2023, Luật Phòng bệnh 2025).\n\n"
        "Với TỪNG ITEM dưới đây, hãy thẩm định và trả về đúng 1 phần tử trong `items`:\n"
        "1. `scope_verdict`:\n"
        "   - Chọn `out_of_scope` nếu câu hỏi hỏi về luật/lĩnh vực NGOÀI 11 bộ luật trên (ví dụ: lao động, đất đai, hôn nhân, thuế, BHXH/BHYT, giáo dục, chứng khoán, ngân hàng, môi trường, đất đai, cư trú, hành chính chuyên ngành khác) HOẶC nhắc rõ văn bản cũ đã bãi bỏ.\n"
        "   - Chọn `insufficient_context` nếu câu hỏi thuộc 11 bộ luật nhưng các đoạn ứng viên cung cấp KHÔNG chứa trực tiếp câu trả lời.\n"
        "   - Chọn `in_scope_grounded` CHỈ KHI có ít nhất 1 đoạn trong danh sách ứng viên trả lời TRỰC TIẾP và CHẮC CHẮN câu hỏi.\n"
        "2. Khi chọn `in_scope_grounded`:\n"
        "   - `matched_chunk_ids`: CHỈ được dùng các `chunk_id` có mặt đúng nguyên văn trong danh sách ứng viên của ITEM đó.\n"
        "   - `short_answer`: nếu `question_type == 'yes_no'` thì BẮT BUỘC ghi đúng `'Có'` hoặc `'Không'`; loại khác tóm tắt trực diện 1 câu.\n"
        "   - `answer`: BẮT BUỘC đủ 3 phần `**Kết luận:**`, `**Căn cứ pháp lý:**`, `**Giải thích:**`. "
        "MỌI con số tiền phạt, thời hạn tù và tên/số hiệu văn bản PHẢI lấy 100% từ văn bản ứng viên 2024-2025 (tuyệt đối không dùng trí nhớ cũ hay bịa đặt).\n\n"
        f"{joined}"
    )


def validate_labeled_item(
    labeled: LabeledPublicItem,
    top_docs: list[dict[str, Any]],
    kb_map: dict[str, dict[str, Any]],
) -> tuple[bool, str, list[str]]:
    """
    Hậu kiểm deterministic 100% trên CPU cho 1 mẫu `in_scope_grounded`.
    Trả về `(is_valid, reason, valid_chunk_ids)`.
    """
    if labeled.scope_verdict != "in_scope_grounded":
        return True, labeled.scope_verdict, []

    allowed_ids = {str(d["chunk_id"]) for d in top_docs}
    valid_ids = [cid for cid in labeled.matched_chunk_ids if cid in allowed_ids and cid in kb_map]
    # Khử trùng giữ thứ tự
    valid_ids = list(dict.fromkeys(valid_ids))
    if not valid_ids:
        return False, "invalid_or_empty_chunk_ids", []

    ans = (labeled.answer or "").strip()
    if not has_irac_3_parts(ans):
        return False, "missing_irac_3_parts", []

    if labeled.question_type == "yes_no":
        sa = (labeled.short_answer or "").strip()
        if sa not in ("Có", "Không"):
            return False, f"invalid_yes_no_short_answer:{sa}", []
    elif not (labeled.short_answer or "").strip():
        return False, "empty_short_answer", []

    source_blob = "\n".join(
        " ".join(
            str(kb_map[cid].get(k) or "")
            for k in ("raw_text", "fine_range", "prison_range", "additional_penalty")
        )
        for cid in valid_ids
    )
    num_ok, num_reason = verify_numeric_grounding(ans, source_blob)
    if not num_ok:
        return False, f"numeric_grounding_fail:{num_reason}", []

    return True, "ok", valid_ids


def build_balanced_abstention_set(
    *,
    abstention_csv: Path,
    routed_community: list[dict[str, Any]],
    routed_ood: list[dict[str, Any]],
    triage_oos_records: list[dict[str, Any]],
    target_total: int = 100,
    max_per_domain: int = 18,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Hợp nhất & cân bằng bộ `test_abstention_v3.jsonl` (~100 câu hỏi thật ngoài 11 bộ luật):
    - Giữ nguyên 100% 30 câu gốc từ `abstention_template.csv` (tương thích đối chiếu v2.1).
    - Bổ sung cân bằng đa lĩnh vực từ các câu `out_of_scope` công khai (TVPL/Zalo/Triage).
    """
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    domain_counts: Counter[str] = Counter()

    # 1. Nạp 30 câu gốc từ abstention_template.csv
    if abstention_csv.exists():
        with abstention_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for rec in csv.DictReader(f):
                q = str(rec.get("your_out_of_scope_question") or "").strip()
                if not q:
                    continue
                dk = normalize_dedup_key(q)
                if dk in seen:
                    continue
                seen.add(dk)
                dom = str(rec.get("out_of_scope_domain") or "out_of_scope").strip()
                selected.append(
                    {
                        "qa_id": str(rec.get("abs_id") or f"ABS_{len(selected)+1:03d}").strip(),
                        "question": q,
                        "question_type": "out_of_scope",
                        "hop_type": "out_of_scope",
                        "linh_vuc": dom,
                        "source": "v21_abstention_template",
                        "short_answer": "ABSTAIN",
                        "answer": "",
                        "evidence_chunk_ids": [],
                    }
                )
                domain_counts[dom.lower()[:16]] += 1

    # 2. Gom toàn bộ ứng viên OOS từ Chặng 2A + kết quả Triage Chặng 2B
    pool: list[dict[str, Any]] = []
    for src_tag, lst in (
        ("public_tvpl_oos", [r for r in routed_community if r.get("route_hint") == "out_of_scope_candidate"]),
        ("public_ood_oos", [r for r in routed_ood if r.get("route_hint") == "out_of_scope_candidate"]),
        ("triage_verified_oos", triage_oos_records),
    ):
        for r in lst:
            q = str(r.get("question") or "").strip()
            dom = str(r.get("oos_domain") or r.get("oos_domain_hint") or "other_oos").strip().lower()
            pool.append({"question": q, "domain": dom, "source": src_tag, "origin_repo": r.get("source_repo", "")})

    rng = random.Random(seed)
    rng.shuffle(pool)

    # Ưu tiên lấy rải đều theo lĩnh vực (round-robin theo domain để đa dạng tối đa)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pool:
        by_dom[item["domain"]].append(item)

    dom_keys = sorted(by_dom.keys())
    per_dom_added: Counter[str] = Counter()
    progressed = True
    while len(selected) < target_total and progressed:
        progressed = False
        for d in dom_keys:
            if len(selected) >= target_total:
                break
            if per_dom_added[d] >= max_per_domain or not by_dom[d]:
                continue
            cand = by_dom[d].pop()
            dk = normalize_dedup_key(cand["question"])
            if not dk or dk in seen:
                continue
            seen.add(dk)
            per_dom_added[d] += 1
            selected.append(
                {
                    "qa_id": f"ABS_V3_{len(selected)+1:03d}",
                    "question": cand["question"],
                    "question_type": "out_of_scope",
                    "hop_type": "out_of_scope",
                    "linh_vuc": d,
                    "source": cand["source"],
                    "source_repo": cand["origin_repo"],
                    "short_answer": "ABSTAIN",
                    "answer": "",
                    "evidence_chunk_ids": [],
                }
            )
            progressed = True

    return selected


def call_gemini_triage_batch(
    client,
    prompt: str,
    preferred_model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[LabeledPublicBatch, str]:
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
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Tat ca model Gemini that bai: {last_err}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Dataset v3.0 — Chặng 2B: Gán nhãn & Tái sinh đáp án IRAC cho câu hỏi công khai")
    parser.add_argument("--community-in", type=Path, default=DEFAULT_COMMUNITY_IN)
    parser.add_argument("--ood-in", type=Path, default=DEFAULT_OOD_IN)
    parser.add_argument("--abstention-csv", type=Path, default=DEFAULT_ABSTENTION_CSV)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn tổng số câu chạy thử (0 = chạy hết)")
    parser.add_argument("--abstention-target", type=int, default=100)
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    args = parser.parse_args(argv)

    logger = setup_logging("label_public_queries")
    load_env_file(ENV_FILE)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thieu GEMINI_API_KEY trong .env!")

    from google import genai

    client = genai.Client(api_key=api_key)
    kb_rows = load_jsonl(KB_PATH)
    kb_map = {str(r["chunk_id"]): r for r in kb_rows}
    retriever = HybridRetriever(index_dir=INDEX_DIR, load_encoder=False)
    verifier = HybridHumanLikenessVerifier(model_path=DEFAULT_MODEL_PATH)
    test_articles = load_v21_test_articles(DATASET_DIR)

    routed_community = load_jsonl(args.community_in)
    routed_ood = load_jsonl(args.ood_in)

    # Chuẩn bị danh sách ứng viên cần Triage (gắn tiền tố ID rõ nguồn để không trùng)
    candidates: list[dict[str, Any]] = []
    for r in routed_community:
        if r.get("route_hint") == "in_scope_candidate":
            candidates.append({**r, "item_id": f"COM_{r['pub_id']}", "track": "community"})
    for r in routed_ood:
        if r.get("route_hint") == "in_scope_candidate":
            candidates.append({**r, "item_id": f"OOD_{r['pub_id']}", "track": "ood"})

    # Nạp cache đã chạy trước đó
    cache_by_id: dict[str, dict[str, Any]] = {}
    if args.cache_path.exists():
        for rec in load_jsonl(args.cache_path):
            if rec.get("item_id"):
                cache_by_id[str(rec["item_id"])] = rec
        logger.info("Da nap cache %d cau da triage truoc do.", len(cache_by_id))

    todo = [c for c in candidates if c["item_id"] not in cache_by_id]
    if args.limit > 0:
        # Khi chạy thử --limit, lấy xen kẽ 1 nửa community và 1 nửa OOD để kiểm tra cả 2 luồng
        todo_com = [c for c in todo if c["track"] == "community"]
        todo_ood = [c for c in todo if c["track"] == "ood"]
        half = max(1, args.limit // 2)
        todo = todo_com[:half] + todo_ood[: max(1, args.limit - half)]

    logger.info(
        "Tong ung vien in_scope_candidate=%d | Da xong=%d | Can chay=%d (batch=%d, workers=%d)",
        len(candidates),
        len(cache_by_id),
        len(todo),
        args.batch_size,
        args.workers,
    )

    # Chuẩn bị Top-5 BM25 (+ Sibling Expansion) cho từng câu todo
    prepared_todo: list[dict[str, Any]] = []
    for c in todo:
        hits = retriever.search(c["question"], mode="bm25", top_k=5, expand_siblings=True, max_total_docs=6)
        top_docs = []
        for h in hits[:5]:
            doc = dict(kb_map.get(str(h["chunk_id"]), h))
            doc["law_name"] = canonical_law_name(doc.get("so_hieu"), doc.get("law_name"))
            top_docs.append(doc)
        prepared_todo.append({**c, "top_docs": top_docs})

    batches = [prepared_todo[i : i + args.batch_size] for i in range(0, len(prepared_todo), args.batch_size)]
    lock = threading.Lock()
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    counters: Counter[str] = Counter()

    def _run_batch(batch_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prompt = build_batch_triage_prompt(batch_entries)
        parsed, used_model = call_gemini_triage_batch(client, prompt, preferred_model=args.model)
        by_id = {x.item_id: x for x in parsed.items}
        out_records: list[dict[str, Any]] = []

        for entry in batch_entries:
            iid = entry["item_id"]
            lbl = by_id.get(iid)
            if lbl is None:
                continue
            ok, reason, valid_ids = validate_labeled_item(lbl, entry["top_docs"], kb_map)
            rec: dict[str, Any] = {
                "item_id": iid,
                "track": entry["track"],
                "source_repo": entry.get("source_repo", ""),
                "source_kind": entry.get("source_kind", ""),
                "question": entry["question"],
                "scope_verdict": lbl.scope_verdict,
                "triage_reason": lbl.reason,
                "oos_domain": lbl.oos_domain,
                "validation_ok": ok,
                "validation_reason": reason,
                "generator_model": used_model,
            }
            if ok and lbl.scope_verdict == "in_scope_grounded" and valid_ids:
                primary_doc = kb_map[valid_ids[0]]
                sh = str(primary_doc.get("so_hieu") or "").strip()
                ds = str(primary_doc.get("dieu_so") or "").strip()
                law_name = canonical_law_name(sh, primary_doc.get("law_name"))
                source_txt = " ".join(str(kb_map[cid].get("raw_text") or "") for cid in valid_ids)
                p_human, feat = verifier.score_question(entry["question"], source_txt)

                # Kiểm tra tất cả các Điều liên quan xem có Điều nào nằm trong bảng test v2.1 không
                ev_arts = {(str(kb_map[cid].get("so_hieu") or ""), str(kb_map[cid].get("dieu_so") or "")) for cid in valid_ids}
                touches_test_art = bool(ev_arts & test_articles)
                if entry["track"] == "ood":
                    split_target = "ood_external"
                else:
                    split_target = "test" if touches_test_art else "train"

                rec.update(
                    {
                        "qa_id": f"{entry['track']}__{iid.lower()}",
                        "split_target": split_target,
                        "touches_v21_test_article": touches_test_art,
                        "chunk_id": valid_ids[0],
                        "evidence_chunk_ids": valid_ids,
                        "hop_type": "multi_hop" if len(ev_arts) > 1 else "single_hop",
                        "question_type": lbl.question_type,
                        "answer_type": "yes_no" if lbl.question_type == "yes_no" else "free_text",
                        "query_origin": f"public_{entry['source_kind']}",
                        "query_style": "casual_scenario",
                        "linh_vuc": str(primary_doc.get("linh_vuc") or ""),
                        "law_name": law_name,
                        "so_hieu": sh,
                        "dieu_so": ds,
                        "khoan_so": str(primary_doc.get("khoan_so") or ""),
                        "article_number": str(primary_doc.get("article_number") or f"Điều {ds}"),
                        "short_answer": lbl.short_answer.strip(),
                        "answer": lbl.answer.strip().replace("\\n", "\n"),
                        "human_likeness_score": p_human,
                        "lexical_overlap": feat["lexical_overlap_to_law"],
                    }
                )
            out_records.append(rec)
        return out_records

    if batches:
        with args.cache_path.open("a", encoding="utf-8") as fcache:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = {pool.submit(_run_batch, b): idx for idx, b in enumerate(batches, start=1)}
                for done_cnt, fut in enumerate(as_completed(futs), start=1):
                    try:
                        recs = fut.result()
                        with lock:
                            for rec in recs:
                                fcache.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                cache_by_id[rec["item_id"]] = rec
                                key = f"{rec['scope_verdict']}_{'ok' if rec['validation_ok'] else 'reject'}"
                                counters[key] += 1
                            fcache.flush()
                        if done_cnt % 5 == 0 or done_cnt == len(batches):
                            logger.info("[Batch %d/%d] counters=%s", done_cnt, len(batches), dict(counters))
                    except Exception as exc:
                        logger.error("Loi batch %d: %s", futs[fut], exc)

    # Tổng hợp & xuất 4 file staging sạch
    all_cached = list(cache_by_id.values())
    scenario_train = [
        r for r in all_cached if r.get("track") == "community" and r.get("validation_ok") and r.get("scope_verdict") == "in_scope_grounded" and r.get("split_target") == "train"
    ]
    scenario_test = [
        r for r in all_cached if r.get("track") == "community" and r.get("validation_ok") and r.get("scope_verdict") == "in_scope_grounded" and r.get("split_target") == "test"
    ]
    ood_external = [
        r for r in all_cached if r.get("track") == "ood" and r.get("validation_ok") and r.get("scope_verdict") == "in_scope_grounded"
    ]
    triage_oos = [r for r in all_cached if r.get("scope_verdict") == "out_of_scope"]

    # Kiểm tra bất biến 0% rò rỉ Điều giữa scenario_train và scenario_test (cũng như với v2.1 test_articles)
    tr_arts = {(r["so_hieu"], r["dieu_so"]) for r in scenario_train}
    te_arts = {(r["so_hieu"], r["dieu_so"]) for r in scenario_test}
    assert len(tr_arts & te_arts) == 0, "Phat hien ro ri Dieu giua public_scenario_train va test!"
    assert len(tr_arts & test_articles) == 0, "Phat hien public_scenario_train cham vao Dieu test v2.1!"

    abstention_v3 = build_balanced_abstention_set(
        abstention_csv=args.abstention_csv,
        routed_community=routed_community,
        routed_ood=routed_ood,
        triage_oos_records=triage_oos,
        target_total=args.abstention_target,
    )

    write_jsonl(scenario_train, DEFAULT_SCENARIO_TRAIN_OUT)
    write_jsonl(scenario_test, DEFAULT_SCENARIO_TEST_OUT)
    write_jsonl(ood_external, DEFAULT_OOD_TEST_OUT)
    write_jsonl(abstention_v3, DEFAULT_ABSTENTION_V3_OUT)

    stats = {
        "total_triaged_cached": len(all_cached),
        "verdict_breakdown": dict(Counter(f"{r['track']}:{r['scope_verdict']}:{'ok' if r['validation_ok'] else 'rej'}" for r in all_cached)),
        "public_scenario_train_count": len(scenario_train),
        "public_scenario_test_count": len(scenario_test),
        "article_leakage_vs_v21_test": 0,
        "test_ood_external_count": len(ood_external),
        "test_ood_by_repo": dict(Counter(r["source_repo"] for r in ood_external)),
        "test_ood_touches_v21_test_article": sum(1 for r in ood_external if r.get("touches_v21_test_article")),
        "test_abstention_v3_count": len(abstention_v3),
        "test_abstention_v3_by_source": dict(Counter(r["source"] for r in abstention_v3)),
    }
    DEFAULT_STATS_OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("=== HOAN THANH CHANG 2B (LABELING) ===")
    logger.info("Stats: %s", json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
