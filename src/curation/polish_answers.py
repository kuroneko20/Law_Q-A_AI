"""
Phase 4.6c: Vá dứt điểm 4 lỗi hệ thống phần trả lời phát hiện từ Human Spot-Check 50 mẫu.

4 lỗi hệ thống được xử lý trên toàn bộ 6.997 mẫu (`train.jsonl`, `test.jsonl`, `test_real_queries.jsonl`, `test_multihop.jsonl`):
  - Tầng 1 (Deterministic CPU — 0 API):
    1. Gộp lại các dòng bị ngắt sai ngay sau tiêu đề `**Kết luận...:**\\n`, `**Căn cứ pháp lý:**\\n`, `**Giải thích...:**\\n` (325 mẫu).
    2. Dọn sạch số rác footnote cuối dòng dạng `. 1`, `. 2` (277 mẫu), tuyệt đối không đụng số tiền/năm tù/số Điều.
  - Tầng 2 (Micro-batch Gemini API — ~31 requests cho 368 mẫu, có checkpoint):
    3. Điền chuẩn `short_answer` cho 116 mẫu bị rỗng (`""`).
    4. Sửa 252 mẫu `statute_lookup` hỏi nội dung (*Ai? Gồm những gì? Trường hợp nào?*) nhưng `short_answer` lại
       chỉ ghi số Điều, đồng thời viết lại trực diện dòng `**Kết luận:**` cho 132 mẫu bị né tránh ("quy định tại Điều X")
       theo chuẩn Direct Answer Alignment (ALQAC / Natural Questions / LegalBench IRAC).

Cách chạy:
    python src/curation/polish_answers.py --workers 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Optional

from pydantic import BaseModel, Field

try:
    from src.common import load_jsonl
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.common import load_jsonl  # type: ignore[no-redef]

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR / ".env"
KB_PATH = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DATASET_DIR = BASE_DIR / "data" / "dataset"
CACHE_DIR = DATASET_DIR / "upgrade_cache"

TARGET_FILES: tuple[str, ...] = (
    "train.jsonl",
    "test.jsonl",
    "test_real_queries.jsonl",
    "test_multihop.jsonl",
)

DEFAULT_MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
)
QUOTA_COOLDOWN_SECONDS = 300

ASK_WHERE_RE = re.compile(
    r"(điều nào|khoản nào|luật nào|văn bản nào|ở đâu|quy định nào|theo điều)",
    re.IGNORECASE,
)
SHORT_IS_ARTICLE_RE = re.compile(r"^(điều\s+\d+|khoản\s+\d+)", re.IGNORECASE)
EVASIVE_CONCL_RE = re.compile(
    r"\*\*Kết luận[^*]*:\*\*[^\n]*(quy định tại|nêu tại|nằm ở)\s+Điều",
    re.IGNORECASE,
)
BROKEN_HEADING_NL_RE = re.compile(
    r"(\*\*(?:Kết luận(?:\s+trực tiếp)?|Căn cứ pháp lý|Giải thích(?:\s+(?:áp dụng|chi tiết))?):\*\*)\s*\n+\s*"
)
TRAILING_LONE_DIGIT_RE = re.compile(r"(\.)\s+\d{1,2}\s*$", re.MULTILINE)
HEADING_SPLIT_RE = re.compile(
    r"\s*(\*\*(?:Căn cứ pháp lý|Giải thích(?:\s+(?:áp dụng|chi tiết))?):\*\*)"
)

POLISH_SYSTEM_PROMPT = """Bạn là chuyên gia biên tập đáp án Legal QA tiếng Việt theo chuẩn Direct Answer Alignment (ALQAC, Natural Questions, LegalBench IRAC).

Nhiệm vụ: Với mỗi câu hỏi pháp lý bị lỗi `short_answer` (bị rỗng hoặc trả nhầm thành số Điều luật trong khi người dùng hỏi nội dung) hoặc bị dòng `**Kết luận:**` né tránh ("được quy định tại Điều X"), hãy viết lại CHÍNH XÁC:

1. `new_short_answer` (BẮT BUỘC khác rỗng, ngắn gọn 1 cụm từ hoặc 1 câu 5–25 từ):
   - Trả lời TRỰC DIỆN đúng loại thực thể câu hỏi đang hỏi:
     * Hỏi **"Ai / Cơ quan nào / Chủ thể nào"** -> nêu thẳng tên chủ thể (vd: `"Người đại diện theo pháp luật hoặc người được ủy quyền công bố thông tin"`).
     * Hỏi **"Gồm những gì / Quyền hạn gì / Trường hợp nào / Điều kiện gì"** -> tóm tắt ngắn các ý cốt lõi có trong `raw_text` (vd: `"Đã lập công, đã quá già yếu hoặc mắc bệnh hiểm nghèo"`).
     * Hỏi **"Bao lâu / Thời hạn nào / Bao nhiêu"** -> nêu thẳng con số/thời hạn chính xác 100% theo `raw_text`.
   - TUYỆT ĐỐI KHÔNG bắt đầu bằng `"Điều X..."` hay `"Khoản Y..."` (trừ khi câu hỏi thật sự hỏi *"ở điều nào / luật nào"*).
   - Nếu câu hỏi là `yes_no`, `new_short_answer` chỉ được là `"Có"` hoặc `"Không"`.

2. `new_conclusion_line` (chỉ cần viết lại khi `needs_conclusion_fix = True`, ngược lại có thể trả chuỗi rỗng `""`):
   - Viết lại đúng 1 câu kết luận trực tiếp (KHÔNG kèm nhãn `**Kết luận:**`, chỉ viết phần nội dung sau dấu `:`), trả lời thẳng nội dung câu hỏi dựa trên `raw_text`, KHÔNG trả lời vòng vo *"được quy định tại Điều X"*.
   - Trung thực tuyệt đối 100% theo `raw_text`, không suy diễn hay bịa thêm bất kỳ con số nào.
   - Giữ nguyên chính xác `qa_id` của từng mẫu."""


class PolishedItem(BaseModel):
    qa_id: str = Field(description="Giữ nguyên chính xác qa_id đầu vào.")
    new_short_answer: str = Field(description="Đáp án ngắn trực diện, trả lời thẳng câu hỏi theo raw_text.")
    new_conclusion_line: str = Field(
        default="",
        description="Nội dung 1 câu thay thế cho dòng Kết luận nếu needs_conclusion_fix=True; ngược lại để rỗng.",
    )


class PolishBatchResponse(BaseModel):
    items: list[PolishedItem]


def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("google_genai").setLevel(logging.WARNING)
    return logging.getLogger("polish_answers")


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


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Tầng 1: Sửa Deterministic (0 tốn API) — Gãy dòng tiêu đề & Rác số lẻ ". 1"
# ---------------------------------------------------------------------------
def clean_answer_formatting_deterministic(answer: str) -> tuple[str, bool, bool]:
    """
    Trả về `(cleaned_answer, fixed_broken_nl, fixed_trailing_digit)`:
    - Gộp các tiêu đề bị ngắt xuống dòng (`**Kết luận:**\\n...` -> `**Kết luận:** ...`).
    - Xóa rác số lẻ 1–2 chữ số đứng sau dấu chấm ở cuối dòng (`. 1` -> `.`).
    - Đảm bảo đúng 3 dòng chuẩn IRAC gọn gàng.
    """
    orig = (answer or "").strip()
    fixed_nl = bool(BROKEN_HEADING_NL_RE.search(orig))
    fixed_digit = bool(TRAILING_LONE_DIGIT_RE.search(orig))

    ans = BROKEN_HEADING_NL_RE.sub(r"\1 ", orig)
    # Tách sạch 3 mục lớn về đúng 3 dòng riêng
    ans = HEADING_SPLIT_RE.sub(r"\n\1", ans)

    cleaned_lines: list[str] = []
    for raw_line in ans.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        line = TRAILING_LONE_DIGIT_RE.sub(r"\1", line)
        cleaned_lines.append(line)

    # Nếu vì lý do gì đó phần nội dung bị tách sang dòng phụ không bắt đầu bằng `**`, gộp lại vào dòng trước
    merged: list[str] = []
    for line in cleaned_lines:
        if merged and not line.startswith("**"):
            merged[-1] = f"{merged[-1]} {line}".strip()
            fixed_nl = True
        else:
            merged.append(line)

    return "\n".join(merged), fixed_nl, fixed_digit


def needs_tier2_polish(row: dict) -> tuple[bool, bool]:
    """
    Trả về `(needs_short_fix, needs_conclusion_fix)`:
    - Lỗi #1: `short_answer` bị rỗng.
    - Lỗi #2: `statute_lookup` hỏi nội dung (không hỏi điều nào/luật nào) nhưng `short_answer` lại bắt đầu bằng `Điều X`/`Khoản Y`.
    - `needs_conclusion_fix`: dòng Kết luận cũng bị né tránh *"quy định tại Điều X"*.
    """
    short_ans = (row.get("short_answer") or "").strip()
    q = row.get("question_clean") or row.get("question") or ""
    ans = row.get("answer") or ""

    is_empty = not short_ans
    is_article_mismatch = (
        row.get("question_type") == "statute_lookup"
        and bool(SHORT_IS_ARTICLE_RE.match(short_ans))
        and not bool(ASK_WHERE_RE.search(q))
    )
    needs_short = is_empty or is_article_mismatch
    needs_concl = is_article_mismatch and bool(EVASIVE_CONCL_RE.search(ans))
    return needs_short, needs_concl


def replace_conclusion_line(answer: str, new_conclusion_body: str) -> str:
    """Thay thế duy nhất dòng đầu tiên (`**Kết luận...:** ...`) mà giữ nguyên Căn cứ pháp lý & Giải thích."""
    body = " ".join((new_conclusion_body or "").split()).strip()
    if not body:
        return answer
    # Loại bỏ nếu model lỡ lặp lại nhãn `**Kết luận...:**`
    body = re.sub(r"^\*\*Kết luận[^*]*:\*\*\s*", "", body, flags=re.IGNORECASE).strip()
    body = re.sub(r"^Kết luận(?:\s+trực tiếp)?:\s*", "", body, flags=re.IGNORECASE).strip()
    if not body:
        return answer

    lines = answer.splitlines()
    if not lines:
        return answer
    m = re.match(r"^(\*\*Kết luận(?:\s+trực tiếp)?:\*\*)\s*", lines[0])
    prefix = m.group(1) if m else "**Kết luận trực tiếp:**"
    lines[0] = f"{prefix} {body}"
    return "\n".join(lines)


def call_gemini_structured(
    client,
    model_name: str,
    user_prompt: str,
    label: str,
    *,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    max_retries: int,
    logger: logging.Logger,
) -> tuple[PolishBatchResponse, str]:
    from google.genai import types

    all_models = [model_name, *[m for m in FALLBACK_MODELS if m != model_name]]
    now = time.time()
    with cooldown_lock:
        active = [m for m in all_models if cooldown_until.get(m, 0.0) <= now]
    models_to_try = active if active else all_models

    last_err: Optional[Exception] = None
    for current_model in models_to_try:
        for attempt in range(max_retries + 1):
            try:
                resp = client.models.generate_content(
                    model=current_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=POLISH_SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=PolishBatchResponse,
                        temperature=0.15,
                    ),
                )
                parsed = resp.parsed if resp.parsed is not None else PolishBatchResponse.model_validate_json(resp.text)
                return parsed, current_model
            except Exception as exc:
                last_err = exc
                err_str = str(exc).lower()
                if any(tok in err_str for tok in ("api_key_invalid", "401", "permission_denied")):
                    raise
                if any(tok in err_str for tok in ("429", "resource_exhausted", "quota")):
                    with cooldown_lock:
                        cooldown_until[current_model] = time.time() + QUOTA_COOLDOWN_SECONDS
                    logger.warning("[%s] Het quota (429) -> chuyen model du phong...", current_model)
                    break
                if any(
                    tok in err_str
                    for tok in ("504", "503", "502", "500", "deadline_exceeded", "timeout", "unavailable", "connection")
                ):
                    if attempt < max_retries:
                        wait_s = 2 * (attempt + 1)
                        logger.warning("[%s] Loi mang/server tam thoi (%s) -> thu lai sau %ds", current_model, label, wait_s)
                        time.sleep(wait_s)
                        continue
                    with cooldown_lock:
                        cooldown_until[current_model] = time.time() + 60
                    break
                if "404" in err_str or "not_found" in err_str:
                    with cooldown_lock:
                        cooldown_until[current_model] = time.time() + 3600
                    break
                raise
    assert last_err is not None
    raise last_err


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4.6c: Va 4 loi he thong phan tra loi tu Human Spot-Check")
    p.add_argument("--batch-size", type=int, default=12, help="So mau gom trong 1 request Gemini (mac dinh: 12)")
    p.add_argument("--workers", type=int, default=2, help="So luong goi song song (mac dinh: 2)")
    p.add_argument("--model", default=None, help=f"Ten model Gemini (mac dinh doc .env hoac {DEFAULT_MODEL})")
    p.add_argument("--retries", type=int, default=2, help="So lan retry khi gap 504/503")
    p.add_argument("--no-api", action="store_true", help="Chi chay Tang 1 deterministic + ap dung cache san co")
    p.add_argument("--verbose", action="store_true", help="Bat debug log")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)
    load_env_file(ENV_FILE)

    kb_by_id = {r["chunk_id"]: r for r in load_jsonl(KB_PATH)}
    datasets: dict[str, list[dict]] = {}
    for fn in TARGET_FILES:
        p = DATASET_DIR / fn
        if p.exists():
            datasets[fn] = load_jsonl(p)

    # 1. Tầng 1: Dọn sạch định dạng deterministic trên toàn bộ 4 file
    total_nl_fixed = 0
    total_digit_fixed = 0
    tier2_targets: dict[str, tuple[dict, bool]] = {}  # qa_id -> (row, needs_concl)

    for fn, rows in datasets.items():
        for r in rows:
            cleaned_ans, f_nl, f_dg = clean_answer_formatting_deterministic(r.get("answer") or "")
            r["answer"] = cleaned_ans
            if f_nl:
                total_nl_fixed += 1
            if f_dg:
                total_digit_fixed += 1

            need_short, need_concl = needs_tier2_polish(r)
            if need_short and r["qa_id"] not in tier2_targets:
                tier2_targets[r["qa_id"]] = (r, need_concl)

    logger.info(
        "[Tang 1 - Deterministic] Da don %d mau gay dong tieu de & %d mau rac so cuoi dong | Can Tang 2: %d mau (%d mau can sua ca Ket luan)",
        total_nl_fixed,
        total_digit_fixed,
        len(tier2_targets),
        sum(1 for _, nc in tier2_targets.values() if nc),
    )

    # 2. Tầng 2: Sửa `short_answer` & dòng `Kết luận` né tránh bằng Gemini Structured Outputs
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "polish_answers_cache.jsonl"
    cached_map = {r["qa_id"]: r for r in load_jsonl(cache_path) if "qa_id" in r}

    pending_items = [(qid, row, need_c) for qid, (row, need_c) in tier2_targets.items() if qid not in cached_map]
    if pending_items and not args.no_api:
        api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            logger.error("Chua cau hinh GEMINI_API_KEY hop le trong %s", ENV_FILE)
            return 1
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90_000))
        model_name = args.model or (os.environ.get("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL
        cooldown_until: dict[str, float] = {}
        cooldown_lock = threading.Lock()
        write_lock = threading.Lock()

        bs = max(1, args.batch_size)
        batches = [pending_items[i : i + bs] for i in range(0, len(pending_items), bs)]
        logger.info(
            "[Tang 2 - Direct Answer Alignment] Dang sua %d mau (%d batches, batch_size=%d, workers=%d)...",
            len(pending_items),
            len(batches),
            bs,
            args.workers,
        )

        def _worker(b_idx: int, batch: list[tuple[str, dict, bool]]) -> int:
            blocks = []
            for qid, r, need_c in batch:
                ev_ids = r.get("evidence_chunk_ids") or [r["chunk_id"]]
                raw_txt = "\n".join((kb_by_id[c].get("raw_text") or "") for c in ev_ids if c in kb_by_id)
                blocks.append(
                    f"=== QA_ID: {qid} | question_type={r.get('question_type')} | needs_conclusion_fix={need_c} ===\n"
                    f"- Câu hỏi: {r.get('question_clean') or r['question']}\n"
                    f"- short_answer hiện tại (đang lỗi): {r.get('short_answer') or '(RỖNG)'}\n"
                    f"- answer hiện tại:\n{r['answer']}\n"
                    f"- raw_text gốc:\n\"\"\"\n{raw_txt[:1100]}\n\"\"\""
                )
            prompt = (
                f"Hãy sửa lại `new_short_answer` (và `new_conclusion_line` nếu `needs_conclusion_fix=True`) "
                f"cho {len(batch)} mẫu sau theo đúng chuẩn Direct Answer Alignment:\n\n"
                + "\n\n".join(blocks)
            )
            try:
                parsed, used_m = call_gemini_structured(
                    client,
                    model_name,
                    prompt,
                    label=f"polish_batch_{b_idx}",
                    cooldown_until=cooldown_until,
                    cooldown_lock=cooldown_lock,
                    max_retries=args.retries,
                    logger=logger,
                )
            except Exception as exc:
                if any(tok in str(exc).lower() for tok in ("api_key_invalid", "401", "permission_denied")):
                    raise
                logger.error("[Polish %d/%d] [ERR] Bo qua batch do loi API: %s", b_idx, len(batches), str(exc).splitlines()[0][:120])
                return 0

            valid_ids = {qid for qid, _, _ in batch}
            saved = 0
            with write_lock, cache_path.open("a", encoding="utf-8", newline="\n") as out_f:
                for it in parsed.items:
                    qid = it.qa_id.strip()
                    ns = " ".join(it.new_short_answer.split()).strip()
                    nc = " ".join(it.new_conclusion_line.split()).strip()
                    if qid in valid_ids and ns:
                        rec = {"qa_id": qid, "new_short_answer": ns, "new_conclusion_line": nc}
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cached_map[qid] = rec
                        saved += 1
            logger.info("[Polish %d/%d] [OK] %d/%d mau (%s)", b_idx, len(batches), saved, len(batch), used_m)
            return saved

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_worker, idx, b) for idx, b in enumerate(batches, start=1)]
            for fut in as_completed(futs):
                fut.result()

    # 3. Áp dụng bản sửa Tầng 2 vào toàn bộ 4 file và ghi xuất
    applied_short = 0
    applied_concl = 0
    for fn, rows in datasets.items():
        for r in rows:
            qid = r["qa_id"]
            need_s, need_c = needs_tier2_polish(r)
            fix = cached_map.get(qid)
            if fix and need_s:
                ns = fix["new_short_answer"].strip()
                if r.get("question_type") == "yes_no":
                    low = ns.lower().rstrip(".!,;")
                    if low in ("có", "co"):
                        ns = "Có"
                    elif low in ("không", "khong"):
                        ns = "Không"
                if ns and not (
                    r.get("question_type") == "statute_lookup"
                    and SHORT_IS_ARTICLE_RE.match(ns)
                    and not ASK_WHERE_RE.search(r.get("question_clean") or r["question"])
                ):
                    r["short_answer"] = ns
                    applied_short += 1

                if need_c and fix.get("new_conclusion_line"):
                    new_ans = replace_conclusion_line(r["answer"], fix["new_conclusion_line"])
                    cleaned_ans, _, _ = clean_answer_formatting_deterministic(new_ans)
                    r["answer"] = cleaned_ans
                    applied_concl += 1

        write_jsonl(rows, DATASET_DIR / fn)

    logger.info(
        "=== HOAN TAT POLISH ANSWERS (PHASE 4.6c) ===\n"
        "  - Da don gay dong tieu de   : %d mau\n"
        "  - Da don rac so cuoi dong   : %d mau\n"
        "  - Da sua short_answer       : %d mau\n"
        "  - Da sua dong Ket luan      : %d mau",
        total_nl_fixed,
        total_digit_fixed,
        applied_short,
        applied_concl,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
