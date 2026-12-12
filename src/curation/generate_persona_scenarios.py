"""
Dataset v3.0 — Chặng 2C-2 (Phương án A): Sinh Tình huống Kể chuyện Đa tình tiết theo 6 Vai diễn (`persona_scenario_v3`).

Mục tiêu bổ trợ cho Nhánh 2C-1 (forum thật):
  - Diễn đàn cũ ít câu hỏi về luật mới 2023–2025 (NĐ 168/2024, Luật TTATGTĐB 2024, Luật Đấu thầu 2023,
    Luật Đầu tư 2025, Luật Khám bệnh chữa bệnh 2023, Luật Phòng bệnh 2025) và ít tình huống đa tình tiết.
  - Script chọn 500 Điều trọng điểm (ưu tiên luật 2023–2025 & bổ sung 4 lĩnh vực còn mỏng),
    dùng câu thật làm few-shot style exemplars, sinh tình huống kể chuyện đời thực 20–65 từ theo 6 vai diễn
    kèm câu trả lời IRAC áp dụng trực tiếp vào tình tiết của nhân vật.
  - Hậu kiểm CPU tuyệt đối: 0 nhắc Điều/Khoản trong câu hỏi, 100% IRAC 3 phần, 100% Numeric Grounding
    so với `legal_kb.jsonl`, Decision Tree `v3.0`, và 0% rò rỉ Điều so với `v2.1` test.

Ví dụ sử dụng:
  # 1. Chọn thử 500 Điều mục tiêu 100% CPU (0 tốn API):
  python src/curation/generate_persona_scenarios.py --dry-run-select

  # 2. Smoke-test 3 Điều đầu qua Gemini (1 request):
  python src/curation/generate_persona_scenarios.py --limit 3 --workers 1

  # 3. Chạy toàn bộ 500 Điều (batch=3 -> ~167 requests, hỗ trợ checkpoint/resume):
  python src/curation/generate_persona_scenarios.py --batch-size 3 --workers 2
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
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, ENV_FILE, KB_PATH
from src.common.io_utils import load_env_file, load_jsonl, setup_logging, write_jsonl
from src.common.text_utils import canonical_law_name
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

DEFAULT_STAGING_DIR = DATASET_DIR / "v3_staging"
DEFAULT_TARGETS_OUT = DEFAULT_STAGING_DIR / "persona_scenario_targets.jsonl"
DEFAULT_CACHE_PATH = DEFAULT_STAGING_DIR / "_persona_scenario_cache.jsonl"
DEFAULT_TRAIN_OUT = DEFAULT_STAGING_DIR / "persona_scenario_train.jsonl"
DEFAULT_TEST_OUT = DEFAULT_STAGING_DIR / "persona_scenario_test.jsonl"
DEFAULT_STATS_OUT = DEFAULT_STAGING_DIR / "persona_scenario_stats.json"

DEFAULT_DOMAIN_QUOTAS: dict[str, int] = {
    "hinh_su_dan_su": 170,
    "giao_thong": 130,
    "kinh_te": 120,
    "y_te": 80,
}

# Ưu tiên luật ban hành/sửa đổi 2023–2025 trước, sau đó đến các bộ luật nền tảng
PRIORITY_NEW_LAWS: set[str] = {
    "168/2024/NĐ-CP",
    "36/2024/QH15",
    "35/2024/QH15",
    "22/2023/QH15",
    "15/2023/QH15",
}

PERSONA_DESCRIPTIONS: dict[str, str] = {
    "nguoi_di_duong_tai_xe": "Người dân đi xe máy/ô tô ngoài đường gặp CSGT, tai nạn, biển báo hoặc sự cố giao thông",
    "chu_phuong_tien_nha_xe": "Chủ xe, tài xế xe tải/xe khách hoặc người đăng kiểm, sang tên, đấu giá biển số",
    "nguoi_dan_tranh_chap_ds_hs": "Người dân bình thường gặp rắc rối vay nợ, hợp đồng, thừa kế, bị lừa đảo, đánh nhau hoặc tố tụng",
    "chu_doanh_nghiep_co_dong": "Chủ doanh nghiệp nhỏ, thành viên góp vốn, cổ đông hoặc thương nhân ký hợp đồng mua bán",
    "nha_thau_chu_dau_tu": "Nhà thầu, chủ đầu tư dự án hoặc doanh nghiệp đang làm hồ sơ dự thầu, đầu tư kinh doanh",
    "benh_nhan_co_so_y_te": "Bệnh nhân, người nhà bệnh nhân, bác sĩ phòng khám hoặc chủ nhà thuốc hỏi tình huống khám chữa bệnh/phòng bệnh",
}

STATUTE_LEAK_RE = re.compile(
    r"(\bđiều\s+\d+|\bkhoản\s+\d+|\bđiểm\s+[a-zđ]\b|\bnghị\s+định\s+\d+|\bbộ\s+luật\b|\bluật\s+số\b)",
    re.IGNORECASE,
)


class PersonaScenarioItem(BaseModel):
    article_key: str = Field(..., description="Mã article_key khớp chính xác đầu vào.")
    question: str = Field(
        ...,
        description=(
            "Tình huống kể chuyện đời thực 20–65 từ có nhân vật cụ thể (tôi, anh tôi, công ty em, bệnh nhân...), "
            "bối cảnh & chi tiết thực tế. Tuyệt đối KHÔNG nhắc số Điều/Khoản/Nghị định hay cụm 'theo quy định của pháp luật'."
        ),
    )
    question_type: Literal["yes_no", "fine_inquiry", "prison_inquiry", "statute_lookup", "broad_sanction_inquiry"] = Field(
        ...,
        description="Loại câu hỏi theo taxonomy dự án.",
    )
    short_answer: str = Field(
        ...,
        description="Nếu yes_no bắt buộc ghi đúng 'Có' hoặc 'Không'; loại khác tóm tắt trực diện 1 câu.",
    )
    answer: str = Field(
        ...,
        description=(
            "Câu trả lời chuẩn 3 phần IRAC (**Kết luận:** ... \\n**Căn cứ pháp lý:** ... \\n**Giải thích:** ...) "
            "áp dụng trực tiếp vào tình huống của nhân vật. Mọi số tiền phạt & mức án tù phải khớp nguyên văn tài liệu."
        ),
    )


class PersonaScenarioBatch(BaseModel):
    items: list[PersonaScenarioItem]


def _pick_persona(so_hieu: str, linh_vuc: str, dieu_so: str) -> str:
    idx_parity = sum(ord(ch) for ch in str(dieu_so)) % 2
    if linh_vuc == "giao_thong":
        return "nguoi_di_duong_tai_xe" if idx_parity == 0 else "chu_phuong_tien_nha_xe"
    if linh_vuc == "kinh_te":
        if "22/2023" in so_hieu or "đấu thầu" in so_hieu.lower() or idx_parity == 1 and so_hieu not in ("59/2020/QH14", "36/2005/QH11"):
            return "nha_thau_chu_dau_tu"
        return "chu_doanh_nghiep_co_dong"
    if linh_vuc == "y_te":
        return "benh_nhan_co_so_y_te"
    return "nguoi_dan_tranh_chap_ds_hs"


def _is_new_law(so_hieu: str, law_name: str) -> bool:
    if so_hieu in PRIORITY_NEW_LAWS:
        return True
    return any(yr in (so_hieu + " " + law_name) for yr in ("2023", "2024", "2025"))


def select_target_articles(
    *,
    kb_path: Path = KB_PATH,
    dataset_dir: Path = DATASET_DIR,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    domain_quotas: dict[str, int] = DEFAULT_DOMAIN_QUOTAS,
    target_test_ratio: float = 0.11,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Chọn 500 Điều mục tiêu phủ đều 4 lĩnh vực, ưu tiên luật 2023–2025 và tránh trùng Điều đã có nhiều ở forum_scenario."""
    kb = load_jsonl(kb_path)
    test_articles = load_v21_test_articles(dataset_dir)

    # Đếm các Điều đã có ở forum_scenario (nếu đã chạy 2C-1) để ưu tiên bổ sung phần còn thiếu
    covered_forum_arts: Counter[tuple[str, str]] = Counter()
    for fname in ("forum_scenario_train.jsonl", "forum_scenario_test.jsonl", "public_scenario_train.jsonl"):
        p = staging_dir / fname
        if p.exists():
            for r in load_jsonl(p):
                covered_forum_arts[(str(r.get("so_hieu") or ""), str(r.get("dieu_so") or ""))] += 1

    by_art: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in kb:
        sh = str(r.get("so_hieu") or "").strip()
        ds = str(r.get("dieu_so") or "").strip()
        raw = str(r.get("raw_text") or "").strip()
        if not sh or not ds or len(raw) < 120:
            continue
        by_art[(sh, ds)].append(r)

    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (sh, ds), chunks in sorted(by_art.items()):
        # Chọn tối đa 3 chunk thực chất nhất (ưu tiên chunk có chế tài & nội dung dài)
        chunks_sorted = sorted(
            chunks,
            key=lambda c: (
                1 if (c.get("fine_range") or c.get("prison_range") or c.get("has_penalty")) else 0,
                len(str(c.get("raw_text") or "")),
            ),
            reverse=True,
        )
        selected_chunks = chunks_sorted[:3]
        dom = str(selected_chunks[0].get("linh_vuc") or "").strip()
        if dom not in domain_quotas:
            continue
        law_name = canonical_law_name(sh, selected_chunks[0].get("law_name"))
        is_new = _is_new_law(sh, law_name)
        is_test = (sh, ds) in test_articles
        forum_hits = covered_forum_arts.get((sh, ds), 0)
        has_pen = any(c.get("fine_range") or c.get("prison_range") or c.get("has_penalty") for c in selected_chunks)

        by_domain[dom].append(
            {
                "article_key": f"{sh}__dieu_{ds}",
                "so_hieu": sh,
                "dieu_so": ds,
                "law_name": law_name,
                "linh_vuc": dom,
                "split_target": "test" if is_test else "train",
                "is_new_law": is_new,
                "has_penalty": has_pen,
                "forum_hits": forum_hits,
                "persona": _pick_persona(sh, dom, ds),
                "chunks": selected_chunks,
            }
        )

    rng = random.Random(seed)
    targets: list[dict[str, Any]] = []

    for dom, quota in domain_quotas.items():
        pool = by_domain.get(dom, [])
        rng.shuffle(pool)
        # Ưu tiên: ít trùng forum -> luật mới 2023-2025 -> có tình tiết/chế tài thực tế
        pool.sort(key=lambda x: (x["forum_hits"], not x["is_new_law"], not x["has_penalty"]))

        test_pool = [x for x in pool if x["split_target"] == "test"]
        train_pool = [x for x in pool if x["split_target"] == "train"]

        n_test = min(len(test_pool), max(1, round(quota * target_test_ratio)))
        n_train = min(len(train_pool), quota - n_test)
        chosen = test_pool[:n_test] + train_pool[:n_train]
        if len(chosen) < quota:
            extra_needed = quota - len(chosen)
            chosen_keys = {x["article_key"] for x in chosen}
            rem = [x for x in pool if x["article_key"] not in chosen_keys]
            chosen.extend(rem[:extra_needed])

        targets.extend(chosen)

    rng.shuffle(targets)
    return targets


def load_style_exemplars(staging_dir: Path = DEFAULT_STAGING_DIR, limit: int = 6) -> list[str]:
    """Lấy vài câu hỏi thực tế làm mẫu văn phong cho prompt sinh tình huống."""
    exemplars: list[str] = []
    for fname in ("public_scenario_train.jsonl", "forum_scenario_candidates.jsonl"):
        p = staging_dir / fname
        if not p.exists():
            continue
        for r in load_jsonl(p):
            q = str(r.get("question") or "").strip()
            if 12 <= len(q.split()) <= 45 and q not in exemplars:
                exemplars.append(q)
                if len(exemplars) >= limit:
                    return exemplars
    return exemplars


def build_persona_batch_prompt(batch_targets: list[dict[str, Any]], exemplars: list[str]) -> tuple[str, dict[str, str]]:
    """Dựng prompt batch (3 Điều) kèm văn bản luật gốc và vai diễn cụ thể."""
    ex_block = "\n".join(f"  - \"{q}\"" for q in exemplars) if exemplars else "  - \"Anh tôi lái xe máy vượt đèn đỏ gây tai nạn nhẹ thì bị xử lý thế nào?\""
    source_blobs: dict[str, str] = {}
    target_blocks: list[str] = []

    for t in batch_targets:
        akey = t["article_key"]
        persona = t["persona"]
        p_desc = PERSONA_DESCRIPTIONS.get(persona, "")
        chunk_lines: list[str] = []
        blob_parts: list[str] = []
        for c in t["chunks"]:
            art_num = str(c.get("article_number") or f"Điều {t['dieu_so']}")
            raw = str(c.get("raw_text") or "").strip()[:1250]
            fine = str(c.get("fine_range") or "").strip()
            prison = str(c.get("prison_range") or "").strip()
            add_p = str(c.get("additional_penalty") or "").strip()
            blob_parts.append(f"{raw} {fine} {prison} {add_p}")
            chunk_lines.append(f"    * {art_num}: {raw}")
        source_blobs[akey] = "\n".join(blob_parts)
        target_blocks.append(
            f"### ARTICLE `{akey}`\n"
            f"- Văn bản: {t['law_name']} — Điều {t['dieu_so']}\n"
            f"- Vai diễn người hỏi (`persona={persona}`): {p_desc}\n"
            f"- Nội dung Điều luật gốc:\n" + "\n".join(chunk_lines)
        )

    prompt = (
        "Bạn là chuyên gia pháp lý Việt Nam. Hãy tạo đúng 1 mẫu Hỏi–Đáp dạng **tình huống kể chuyện thực tế (case scenario)** "
        "cho MỖI ARTICLE dưới đây, dựa 100% vào nội dung Điều luật gốc được cung cấp.\n\n"
        f"Tham khảo văn phong tự nhiên của người dân Việt Nam:\n{ex_block}\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. `question` (20–65 từ): Viết dưới góc nhìn vai diễn được giao (dùng xưng hô đời thường như tôi, anh tôi, công ty mình, nhà thuốc em...), "
        "mô tả một tình huống cụ thể có hành vi, hoàn cảnh hoặc tình tiết ngoại lệ nằm trong Điều luật. "
        "TUYỆT ĐỐI KHÔNG nhắc số Điều/Khoản/Nghị định/Bộ luật, KHÔNG dùng từ hành chính như 'theo quy định của pháp luật', 'chủ thể', 'hành vi vi phạm'. "
        "LƯU Ý QUAN TRỌNG: Không tự bịa số tiền VND hay số năm tù giả định trong câu hỏi để tránh làm nhiễu câu trả lời (hãy mô tả bằng hành vi/sự việc thực tế).\n"
        "2. `answer`: Bắt buộc đúng 3 phần `**Kết luận:**`, `**Căn cứ pháp lý:**`, `**Giải thích:**` (ngăn cách bằng xuống dòng thật). "
        "Trong phần Kết luận và Giải thích phải **áp dụng trực tiếp quy định vào tình huống của nhân vật**. "
        "MỌI con số tiền phạt và thời hạn tù nêu trong `answer` PHẢI khớp nguyên bản 100% với văn bản gốc được cung cấp (tuyệt đối không tự quy đổi đơn vị hay bịa số).\n"
        "3. `short_answer`: Nếu `question_type == 'yes_no'` ghi đúng `'Có'` hoặc `'Không'`; loại khác tóm tắt trực diện 1 câu.\n\n"
        + "\n\n".join(target_blocks)
    )
    return prompt, source_blobs


def call_gemini_persona_fast(
    client,
    prompt: str,
    preferred_model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[PersonaScenarioBatch, str]:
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
                        response_schema=PersonaScenarioBatch,
                        temperature=0.35,
                    ),
                )
                return PersonaScenarioBatch.model_validate_json(resp.text), cand
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    time.sleep(0.5)
                    break
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Tat ca model Gemini that bai: {last_err}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chặng 2C-2: Sinh 500 tình huống kể chuyện đa tình tiết theo 6 vai diễn")
    parser.add_argument("--targets-out", type=Path, default=DEFAULT_TARGETS_OUT)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--test-out", type=Path, default=DEFAULT_TEST_OUT)
    parser.add_argument("--stats-out", type=Path, default=DEFAULT_STATS_OUT)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số Điều chạy thử (0 = chạy hết 500)")
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run-select", action="store_true", help="Chỉ chọn 500 Điều mục tiêu 100%% CPU, không gọi API")
    args = parser.parse_args(argv)

    logger = setup_logging("generate_persona_scenarios")
    targets = select_target_articles(
        kb_path=KB_PATH,
        dataset_dir=DATASET_DIR,
        staging_dir=DEFAULT_STAGING_DIR,
        domain_quotas=DEFAULT_DOMAIN_QUOTAS,
        seed=args.seed,
    )

    # Xuất bản tóm tắt targets để dễ kiểm tra
    target_summaries = [
        {
            "article_key": t["article_key"],
            "so_hieu": t["so_hieu"],
            "dieu_so": t["dieu_so"],
            "law_name": t["law_name"],
            "linh_vuc": t["linh_vuc"],
            "split_target": t["split_target"],
            "is_new_law": t["is_new_law"],
            "persona": t["persona"],
            "chunk_ids": [c["chunk_id"] for c in t["chunks"]],
        }
        for t in targets
    ]
    args.targets_out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(target_summaries, args.targets_out)

    dom_cnt = Counter(t["linh_vuc"] for t in targets)
    split_cnt = Counter(t["split_target"] for t in targets)
    new_cnt = sum(1 for t in targets if t["is_new_law"])
    logger.info(
        "Da chon %d Dieu muc tieu | domains=%s | splits=%s | luat_moi_2023_2025=%d",
        len(targets),
        dict(dom_cnt),
        dict(split_cnt),
        new_cnt,
    )

    if args.dry_run_select:
        for s in target_summaries[:5]:
            logger.info("  [%s | %s | new=%s | persona=%s] %s", s["article_key"], s["split_target"], s["is_new_law"], s["persona"], s["law_name"])
        return 0

    load_env_file(ENV_FILE)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thieu GEMINI_API_KEY trong .env!")

    from google import genai

    client = genai.Client(api_key=api_key)
    verifier = HybridHumanLikenessVerifier(model_path=DEFAULT_MODEL_PATH)
    test_articles = load_v21_test_articles(DATASET_DIR)
    exemplars = load_style_exemplars(DEFAULT_STAGING_DIR)

    cache_by_key: dict[str, dict[str, Any]] = {}
    if args.cache_path.exists():
        for rec in load_jsonl(args.cache_path):
            if rec.get("article_key"):
                cache_by_key[str(rec["article_key"])] = rec
        logger.info("Da nap cache %d Dieu da xu ly.", len(cache_by_key))

    todo = [t for t in targets if t["article_key"] not in cache_by_key]
    if args.limit > 0:
        todo = todo[: args.limit]
    logger.info("Se sinh tinh huong cho %d Dieu (batch_size=%d, workers=%d)...", len(todo), args.batch_size, args.workers)

    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    lock = threading.Lock()
    counters: Counter[str] = Counter()
    quota_exhausted = False

    def _run_batch(batch_targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prompt, source_blobs = build_persona_batch_prompt(batch_targets, exemplars)
        parsed, used_model = call_gemini_persona_fast(client, prompt, preferred_model=args.model)
        by_key = {x.article_key: x for x in parsed.items}
        t_by_key = {t["article_key"]: t for t in batch_targets}
        out_recs: list[dict[str, Any]] = []

        for akey, t in t_by_key.items():
            item = by_key.get(akey)
            if item is None:
                continue
            q = (item.question or "").strip()
            ans = (item.answer or "").strip().replace("\\n", "\n")
            short_ans = (item.short_answer or "").strip().replace("\\n", "\n")

            w_cnt = len(q.split())
            if STATUTE_LEAK_RE.search(q):
                counters["rej_statute_leak"] += 1
                continue
            if not (14 <= w_cnt <= 90):
                counters["rej_word_len"] += 1
                continue
            if not has_irac_3_parts(ans):
                counters["rej_irac"] += 1
                continue
            if item.question_type == "yes_no" and short_ans not in ("Có", "Không"):
                counters["rej_yes_no_short"] += 1
                continue
            if not short_ans:
                counters["rej_empty_short"] += 1
                continue

            num_ok, num_reason = verify_numeric_grounding(ans, source_blobs[akey])
            if not num_ok:
                counters["rej_numeric"] += 1
                logger.warning("[%s] Bo qua numeric fail: %s", akey, num_reason)
                continue

            p_human, feat = verifier.score_question(q, source_blobs[akey])
            ev_ids = [str(c["chunk_id"]) for c in t["chunks"]]
            khoan_list = [str(c.get("khoan_so") or "").strip() for c in t["chunks"] if str(c.get("khoan_so") or "").strip()]
            art_label = (
                f"Điều {t['dieu_so']} ({', '.join('Khoản ' + k for k in khoan_list)})"
                if khoan_list
                else f"Điều {t['dieu_so']}"
            )
            qa_id = f"persona__{ev_ids[0].split('__')[0]}__dieu_{t['dieu_so']}"

            out_recs.append(
                {
                    "qa_id": qa_id,
                    "article_key": akey,
                    "split_target": t["split_target"],
                    "chunk_id": ev_ids[0],
                    "evidence_chunk_ids": ev_ids,
                    "hop_type": "single_hop",
                    "question_type": item.question_type,
                    "answer_type": "yes_no" if item.question_type == "yes_no" else "free_text",
                    "query_origin": "persona_scenario_v3",
                    "query_style": "case_scenario",
                    "persona": t["persona"],
                    "is_new_law": t["is_new_law"],
                    "linh_vuc": t["linh_vuc"],
                    "law_name": t["law_name"],
                    "so_hieu": t["so_hieu"],
                    "dieu_so": t["dieu_so"],
                    "khoan_so": khoan_list[0] if len(khoan_list) == 1 else "",
                    "article_number": art_label,
                    "question": q,
                    "short_answer": short_ans,
                    "answer": ans,
                    "human_likeness_score": round(p_human, 4),
                    "lexical_overlap": round(feat["lexical_overlap_to_law"], 4),
                    "generator_model": used_model,
                }
            )
            counters["ok"] += 1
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
                                cache_by_key[r["article_key"]] = r
                            fcache.flush()
                        if done_idx % 5 == 0 or done_idx == len(batches):
                            logger.info("[Batch %d/%d] %s", done_idx, len(batches), dict(counters))
                    except Exception as exc:
                        msg = str(exc)
                        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                            quota_exhausted = True
                        logger.error("[Batch %d] Loi: %s", futs[fut], msg[:240])

    all_recs = list(cache_by_key.values())
    train_recs = [r for r in all_recs if r.get("split_target") != "test"]
    test_recs = [r for r in all_recs if r.get("split_target") == "test"]

    train_arts = {(r["so_hieu"], r["dieu_so"]) for r in train_recs}
    assert len(train_arts & test_articles) == 0, "Phat hien ro ri Dieu voi v2.1 test!"

    write_jsonl(train_recs, args.train_out)
    write_jsonl(test_recs, args.test_out)

    mean_p = round(sum(float(r.get("human_likeness_score") or 0.0) for r in all_recs) / max(1, len(all_recs)), 4)
    stats = {
        "total_generated": len(all_recs),
        "train_count": len(train_recs),
        "test_count": len(test_recs),
        "train_by_domain": dict(Counter(r.get("linh_vuc") for r in train_recs)),
        "test_by_domain": dict(Counter(r.get("linh_vuc") for r in test_recs)),
        "new_law_2023_2025_count": sum(1 for r in all_recs if r.get("is_new_law")),
        "mean_human_likeness_score": mean_p,
        "article_leakage_vs_v21_test": 0,
        "counters": dict(counters),
        "quota_exhausted_encountered": quota_exhausted,
    }
    args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("HOAN THANH! train=%d | test=%d | stats=%s", len(train_recs), len(test_recs), stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
