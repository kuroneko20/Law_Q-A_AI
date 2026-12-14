"""
Giai đoạn 4: Sinh dữ liệu Q&A pháp lý đa phong cách, hậu kiểm tự động & chia Train/Test.

Tham chiếu thiết kế:
- `docs/specs/qa_prompt_spec.md` (ALQAC + LegalBench IRAC + RAFT + MS MARCO/Zalo Multi-Style)
- `docs/specs/qa_data_generation_guide.md` (Stratified Sampling + Data QA + Group Split 90/10)

Khả năng xử lý nhiều bản ghi cùng lúc (2 tầng):
1. Micro-Batching (`--batch-size 4`): Gom nhiều bản ghi `legal_kb` vào 1 lần gọi LLM Structured Outputs
   (giảm 3-4 lần số lượng API requests, tự động fallback gọi lẻ nếu sót bản ghi).
2. Đa luồng (`--workers N`): Có thể chạy nhiều batch song song (thread-safe checkpoint & model cooldown).

Đầu vào : `data/structured/legal_kb.jsonl`
Đầu ra  :
  - `data/dataset/all_qa_raw.jsonl`  (checkpoint thô từ LLM)
  - `data/dataset/all_qa.jsonl`      (sau hậu kiểm tự động Data QA)
  - `data/dataset/train.jsonl`       (90% - Group Split theo Điều luật, 0% data leakage)
  - `data/dataset/test.jsonl`        (10% - sạch để đánh giá Phase 7)
  - `data/dataset/qa_stats.json`     (thống kê phân bố nhãn, độ dài câu hỏi, rò rỉ)

Ví dụ chạy thử 8 bản ghi (gom 4 bản ghi / 1 lần gọi LLM):
    python src/qa/generate_qa.py --limit 8 --batch-size 4

Chạy song song 2 luồng x 4 bản ghi (= 8 bản ghi cùng lúc):
    python src/qa/generate_qa.py --batch-size 4 --workers 2
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
from statistics import median
import threading
import time
from typing import Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Đường dẫn & cấu hình mặc định
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DATASET_DIR = BASE_DIR / "data" / "dataset"
ENV_FILE = BASE_DIR / ".env"

DEFAULT_MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
)
QUOTA_COOLDOWN_SECONDS = 300

# Từ khóa nhận diện điều khoản thi hành / thủ tục hành chính cuối văn bản (loại bỏ khi sampling)
BOILERPLATE_PATTERNS = re.compile(
    r"(hiệu lực thi hành|trách nhiệm thi hành|tổ chức thực hiện|điều khoản thi hành|"
    r"chánh văn phòng|các bộ trưởng, thủ trưởng cơ quan ngang bộ chịu trách nhiệm thi hành)",
    re.IGNORECASE,
)

# Cụm từ rò rỉ kỹ thuật cần chặn ở bước hậu kiểm
PROMPT_LEAK_PATTERNS = re.compile(
    r"(raw_text|json đầu vào|bản ghi đầu vào|ngữ cảnh được cung cấp|dữ liệu đầu vào)",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """Bạn là chuyên gia xây dựng dữ liệu huấn luyện Legal AI (Vietnamese Legal NLP) theo chuẩn học thuật ALQAC, LegalBench (IRAC), RAFT và phân phối câu hỏi thực tế (MS MARCO / Zalo Legal).

Nhiệm vụ của bạn: Đọc MỘT hoặc NHIỀU bản ghi pháp luật Việt Nam có cấu trúc (mỗi bản ghi có `chunk_id` riêng) và sinh bộ câu hỏi – câu trả lời (Q&A) chất lượng cao bằng tiếng Việt cho TỪNG bản ghi.

==================================================
I. QUY TẮC SINH CÂU HỎI (AUTHENTIC USER QUERIES)
==================================================
1. TUYỆT ĐỐI tránh viết câu hỏi dài dòng, hàn lâm như đề thi luật:
   - Dùng ngôn ngữ đời thường người Việt hay nói (ví dụ: "tông xe", "vượt đèn vàng", "đánh người", "uống bia chạy xe", "quên mang bằng lái") thay vì chép lại nguyên văn cụm từ pháp lý trong `raw_text`.
   - KHÔNG tiết lộ sẵn số Điều/Khoản trong câu hỏi dạng `statute_lookup` hoặc `yes_no`.
2. Tuân thủ phong cách `query_style` của từng câu:
   - `short_colloquial` (5–12 từ): Siêu ngắn, LƯỢC BỎ CHỦ NGỮ, hỏi thẳng như gõ Google/chatbot (vd: "Vượt đèn vàng có bị phạt không?", "Cố ý tông xe vào bạn bị gì?", "Không mang bằng lái phạt bao nhiêu?").
   - `casual_scenario` (10–18 từ): Tình huống đời thường ngắn gọn, ngôi xưng tự nhiên ("tôi", "mình", "bạn tôi"), có thể thiếu dữ kiện kỹ thuật (không cần nhét tỷ lệ thương tật % vào câu hỏi nếu người dân không tự nói).
   - `formal_lookup` (10–20 từ): Câu hỏi tra cứu rõ ràng về điều luật, khái niệm hoặc mức khung quy định.
   -> Hãy ưu tiên dùng `target_query_style` được giao cho bản ghi đối với các câu `yes_no`, `fine_inquiry`, `prison_inquiry`; riêng câu `statute_lookup` có thể dùng `short_colloquial` hoặc `formal_lookup`.
3. Phân loại bắt buộc theo điều kiện dữ liệu của từng bản ghi:
   - `yes_no` (Bắt buộc sinh 1 câu): Hỏi đúng/sai ("có bị phạt không / có vi phạm không / có được phép không"). Tuân thủ gợi ý `preferred_yes_no` nếu văn bản có ngoại lệ/điều kiện phù hợp để cân bằng nhãn `"Có"` và `"Không"`.
   - `fine_inquiry` (CHỈ sinh 1 câu nếu `fine_range` khác null): Hỏi mức phạt tiền. Nếu `fine_range` là null -> BẮT BUỘC BỎ QUA.
   - `prison_inquiry` (CHỈ sinh 1 câu nếu `prison_range` khác null): Hỏi hành vi có đi tù không và mức án tù. Nếu `prison_range` là null -> BẮT BUỘC BỎ QUA.
   - `statute_lookup` (Bắt buộc sinh 1 câu): Hỏi hành vi/quy định đó nằm ở điều luật, văn bản nào và nội dung chính là gì.

==================================================
II. QUY TẮC SINH CÂU TRẢ LỜI (IRAC + RAFT GROUNDED)
==================================================
- Trung thực tuyệt đối (Zero Hallucination): CHỈ dùng thông tin trong `raw_text` và metadata của chính bản ghi đó. TUYỆT ĐỐI không bịa số tiền phạt, năm tù hay điều luật ngoài văn bản.
- Xử lý câu hỏi thiếu dữ kiện (`underspecified`): Nếu câu hỏi người dùng ngắn và chưa nêu đủ điều kiện (ví dụ chưa nói loại phương tiện hoặc mức thương tích), hãy nêu rõ điều kiện/ngưỡng áp dụng có trong `raw_text`.
- BẮT BUỘC xuống dòng bằng `\n` giữa 3 mục và ưu tiên chèn 1 cụm trích dẫn nguyên văn ngắn trong ngoặc kép `"..."` từ `raw_text`:

1) Với `answer_type = "yes_no"`:
   - `short_answer`: Chỉ được là đúng `"Có"` hoặc `"Không"`.
   - `answer`:
**Kết luận:** [Có/Không], [khẳng định trực tiếp tình huống trong 1 câu].
**Căn cứ pháp lý:** [article_number], [law_name].
**Giải thích áp dụng:** [Đối chiếu tình huống với quy định trong `raw_text`, kèm trích dẫn ngắn và mức phạt/ngoại lệ nếu có].

2) Với `answer_type = "free_text"`:
   - `short_answer`: Tóm tắt trực tiếp đáp án cốt lõi (đúng con số `fine_range` / `prison_range` hoặc đúng `article_number, law_name`).
   - `answer`:
**Kết luận trực tiếp:** [Nêu thẳng mức phạt tiền / khung án tù / Điều khoản và tên văn bản luật].
**Căn cứ pháp lý:** [article_number], [law_name].
**Giải thích chi tiết:** [Tóm tắt điều kiện áp dụng, các ngưỡng cụ thể nếu câu hỏi thiếu dữ kiện, và hình phạt bổ sung nếu có trong `raw_text`].

- Không dùng các từ kỹ thuật như "JSON đầu vào", "raw_text", "ngữ cảnh được cung cấp".
- Khi xử lý nhiều bản ghi (batch), PHẢI trả về đủ từng `chunk_id` đầu vào, không gộp lẫn giữa các `chunk_id`.
"""


# ---------------------------------------------------------------------------
# Pydantic Schemas cho Gemini Structured Outputs
# ---------------------------------------------------------------------------
class GeneratedQAItem(BaseModel):
    question_type: Literal["yes_no", "fine_inquiry", "prison_inquiry", "statute_lookup"] = Field(
        description="Loại câu hỏi theo taxonomy."
    )
    answer_type: Literal["yes_no", "free_text"] = Field(
        description="'yes_no' cho câu hỏi đúng/sai, 'free_text' cho các câu còn lại."
    )
    query_style: Literal["short_colloquial", "casual_scenario", "formal_lookup"] = Field(
        description="Phong cách câu hỏi đã sử dụng."
    )
    question: str = Field(description="Câu hỏi tự nhiên của người dùng bằng tiếng Việt.")
    short_answer: str = Field(
        description="'Có' hoặc 'Không' nếu answer_type='yes_no'; hoặc đáp án cốt lõi ngắn gọn nếu 'free_text'."
    )
    answer: str = Field(
        description="Câu trả lời đầy đủ 3 phần xuống dòng (**Kết luận...**, **Căn cứ pháp lý:**, **Giải thích...**)."
    )


class SingleChunkQAResponse(BaseModel):
    qa_items: list[GeneratedQAItem] = Field(description="Danh sách 2 đến 4 cặp Q&A sinh từ bản ghi.")


class BatchChunkQAGroup(BaseModel):
    chunk_id: str = Field(description="Giữ nguyên chính xác chunk_id của bản ghi đầu vào.")
    qa_items: list[GeneratedQAItem] = Field(description="Danh sách 2 đến 4 cặp Q&A của chunk_id này.")


class BatchQAResponse(BaseModel):
    chunks: list[BatchChunkQAGroup] = Field(
        description="Danh sách kết quả Q&A tương ứng với từng chunk_id trong batch."
    )


# ---------------------------------------------------------------------------
# Tiện ích môi trường, logging & nạp dữ liệu
# ---------------------------------------------------------------------------
def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("google_genai").setLevel(logging.WARNING)
    return logging.getLogger("generate_qa")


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
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def load_processed_chunk_ids(raw_qa_path: Path, done_log_path: Path) -> set[str]:
    done: set[str] = set()
    for row in load_jsonl(raw_qa_path):
        cid = row.get("chunk_id")
        if cid:
            done.add(str(cid))
    if done_log_path.exists():
        for line in done_log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                done.add(line.strip())
    return done


# ---------------------------------------------------------------------------
# Bước 1: Lọc điều khoản thi hành, Stratified Sampling & Gán Query Style
# ---------------------------------------------------------------------------
def is_boilerplate_chunk(kb_row: dict) -> bool:
    if kb_row.get("has_penalty") or kb_row.get("fine_range") or kb_row.get("prison_range"):
        return False
    raw = (kb_row.get("raw_text") or "").strip()
    if len(raw) < 90:
        return True
    first_line = raw.splitlines()[0] if raw else ""
    if BOILERPLATE_PATTERNS.search(first_line):
        return True
    if len(raw) < 350 and BOILERPLATE_PATTERNS.search(raw):
        return True
    return False


def select_target_kb_records(
    kb_rows: list[dict],
    *,
    sampling: str = "stratified",
    non_penalty_cap: int = 500,
    seed: int = 42,
) -> list[dict]:
    """
    Chọn tập bản ghi mục tiêu từ legal_kb.jsonl (deterministic theo seed để tương thích checkpoint):
    - Loại bỏ điều khoản thi hành/thủ tục rỗng.
    - 'all': giữ toàn bộ bản ghi hợp lệ.
    - 'stratified': lấy 100% nhóm có chế tài + lấy mẫu cân bằng theo từng văn bản cho nhóm không chế tài.
    """
    valid_rows = [r for r in kb_rows if not is_boilerplate_chunk(r)]
    if sampling == "all":
        return valid_rows

    penalty_rows: list[dict] = []
    non_penalty_by_law: dict[str, list[dict]] = defaultdict(list)

    for r in valid_rows:
        if r.get("has_penalty") or r.get("fine_range") or r.get("prison_range"):
            penalty_rows.append(r)
        else:
            law_key = str(r.get("so_hieu") or r.get("law_name") or "unknown")
            non_penalty_by_law[law_key].append(r)

    rng = random.Random(seed)
    sampled_non_penalty: list[dict] = []
    total_non_penalty = sum(len(v) for v in non_penalty_by_law.values())

    if non_penalty_cap >= total_non_penalty:
        for group in non_penalty_by_law.values():
            sampled_non_penalty.extend(group)
    elif non_penalty_cap > 0 and non_penalty_by_law:
        # Phân bổ đều tối thiểu cho mỗi văn bản + phần dư theo tỷ lệ kích thước
        n_laws = len(non_penalty_by_law)
        base_quota = max(10, non_penalty_cap // (n_laws * 2))
        remaining = max(0, non_penalty_cap - base_quota * n_laws)

        for law_key in sorted(non_penalty_by_law.keys()):
            pool = list(non_penalty_by_law[law_key])
            rng.shuffle(pool)
            extra = round(remaining * (len(pool) / max(1, total_non_penalty)))
            take = min(len(pool), base_quota + extra)
            sampled_non_penalty.extend(pool[:take])

        # Cắt gọn nếu vượt nhẹ do làm tròn
        if len(sampled_non_penalty) > non_penalty_cap:
            rng.shuffle(sampled_non_penalty)
            sampled_non_penalty = sampled_non_penalty[:non_penalty_cap]

    selected_ids = {r["chunk_id"] for r in penalty_rows} | {r["chunk_id"] for r in sampled_non_penalty}
    # Giữ nguyên thứ tự gốc trong legal_kb.jsonl để dễ theo dõi tiến độ
    return [r for r in valid_rows if r["chunk_id"] in selected_ids]


def assign_target_style_and_polarity(chunk_id: str) -> tuple[str, str]:
    """
    Gán tất định (deterministic hash) theo tỷ lệ:
    - 40% short_colloquial | 40% casual_scenario | 20% formal_lookup
    - Gợi ý nhãn yes_no cân bằng ~50% Có / ~50% Không (nếu điều luật có ngoại lệ/ngưỡng).
    """
    h = int(hashlib.md5(chunk_id.encode("utf-8")).hexdigest()[:8], 16)
    bucket = h % 10
    if bucket < 4:
        style = "short_colloquial"
    elif bucket < 8:
        style = "casual_scenario"
    else:
        style = "formal_lookup"

    polarity = (
        "Ưu tiên đặt tình huống ngoại lệ/không vi phạm để đáp án là 'Không' (nếu văn bản cho phép); nếu không có ngoại lệ rõ ràng thì đặt tình huống đáp án 'Có'."
        if (h // 10) % 2 == 0
        else "Đặt tình huống thực tế có đáp án là 'Có' (hoặc 'Không' nếu điều luật là quy định cấm/miễn trừ)."
    )
    return style, polarity


# ---------------------------------------------------------------------------
# Bước 2: Gọi Gemini API (Micro-Batch + Cooldown + Thread-safe)
# ---------------------------------------------------------------------------
def _format_kb_block(kb_row: dict) -> str:
    style, polarity_hint = assign_target_style_and_polarity(kb_row["chunk_id"])
    return (
        f"=== CHUNK_ID: {kb_row['chunk_id']} ===\n"
        f"- Phong cách câu hỏi ưu tiên (target_query_style): {style}\n"
        f"- Gợi ý cân bằng câu yes_no (preferred_yes_no): {polarity_hint}\n"
        f"- Tên văn bản (law_name): {kb_row.get('law_name')}\n"
        f"- Điều/Khoản (article_number): {kb_row.get('article_number')}\n"
        f"- Tính chất (status): {kb_row.get('status')}\n"
        f"- Có chế tài (has_penalty): {kb_row.get('has_penalty')}\n"
        f"- Khung phạt tiền (fine_range): {kb_row.get('fine_range')}\n"
        f"- Khung phạt tù (prison_range): {kb_row.get('prison_range')}\n"
        f"- Hình phạt bổ sung (additional_penalty): {kb_row.get('additional_penalty')}\n"
        f"- Từ khóa đời thường (keywords): {kb_row.get('keywords')}\n"
        f"Nội dung gốc (raw_text):\n\"\"\"\n{kb_row.get('raw_text', '')}\n\"\"\""
    )


def _call_gemini_structured(
    client,
    model_name: str,
    user_prompt: str,
    response_schema,
    label: str,
    *,
    temperature: float = 0.3,
    fallback_models: tuple[str, ...] = FALLBACK_MODELS,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    max_retries: int = 2,
    logger: logging.Logger,
):
    from google.genai import types

    all_models = [model_name, *[m for m in fallback_models if m != model_name]]
    now = time.time()
    with cooldown_lock:
        active_models = [m for m in all_models if cooldown_until.get(m, 0.0) <= now]
    models_to_try = active_models if active_models else all_models

    last_err: Optional[Exception] = None

    for current_model in models_to_try:
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                )
                parsed = (
                    response.parsed
                    if response.parsed is not None
                    else response_schema.model_validate_json(response.text)
                )
                return parsed, current_model
            except Exception as exc:
                last_err = exc
                err_str = str(exc).lower()
                if any(tok in err_str for tok in ("api_key_invalid", "401", "permission_denied")):
                    raise

                if any(tok in err_str for tok in ("429", "resource_exhausted", "quota")):
                    with cooldown_lock:
                        cooldown_until[current_model] = time.time() + QUOTA_COOLDOWN_SECONDS
                    logger.warning(
                        "[%s] Het quota (429) -> tam nghi %ds, chuyen ngay sang model du phong...",
                        current_model,
                        QUOTA_COOLDOWN_SECONDS,
                    )
                    break

                is_transient = any(tok in err_str for tok in ("503", "500", "timeout", "unavailable"))
                if is_transient and attempt < max_retries:
                    wait_s = 2 * (attempt + 1)
                    logger.warning(
                        "[%s] Qua tai tam thoi voi %s -> thu lai sau %ds (%d/%d)",
                        current_model,
                        label,
                        wait_s,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(wait_s)
                    continue

                if is_transient or "404" in err_str or "not_found" in err_str:
                    with cooldown_lock:
                        cooldown_until[current_model] = time.time() + 60
                    logger.warning("[%s] Khong kha dung -> chuyen sang model du phong...", current_model)
                    break
                raise

    assert last_err is not None
    raise last_err


def generate_batch_qa(
    client,
    model_name: str,
    batch: list[dict],
    *,
    temperature: float,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    max_retries: int,
    logger: logging.Logger,
) -> tuple[dict[str, list[GeneratedQAItem]], str]:
    blocks = [_format_kb_block(item) for item in batch]
    user_prompt = (
        f"Hãy sinh bộ Q&A chuẩn pháp lý cho {len(batch)} bản ghi dưới đây. "
        "Trả về đầy đủ từng phần tử với `chunk_id` giữ nguyên chính xác:\n\n"
        + "\n\n".join(blocks)
    )
    parsed, used_model = _call_gemini_structured(
        client,
        model_name,
        user_prompt,
        BatchQAResponse,
        label=f"batch({len(batch)}: {batch[0]['chunk_id']}..)",
        temperature=temperature,
        cooldown_until=cooldown_until,
        cooldown_lock=cooldown_lock,
        max_retries=max_retries,
        logger=logger,
    )
    mapped: dict[str, list[GeneratedQAItem]] = {}
    for group in parsed.chunks:
        cid = group.chunk_id.strip()
        if cid and group.qa_items:
            mapped[cid] = group.qa_items
    return mapped, used_model


def generate_single_qa(
    client,
    model_name: str,
    kb_row: dict,
    *,
    temperature: float,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    max_retries: int,
    logger: logging.Logger,
) -> tuple[list[GeneratedQAItem], str]:
    user_prompt = (
        "Hãy sinh bộ Q&A chuẩn pháp lý từ bản ghi sau:\n\n"
        + _format_kb_block(kb_row)
    )
    parsed, used_model = _call_gemini_structured(
        client,
        model_name,
        user_prompt,
        SingleChunkQAResponse,
        label=kb_row["chunk_id"],
        temperature=temperature,
        cooldown_until=cooldown_until,
        cooldown_lock=cooldown_lock,
        max_retries=max_retries,
        logger=logger,
    )
    return parsed.qa_items, used_model


def build_batches(kb_rows: list[dict], batch_size: int, max_batch_chars: int) -> list[list[dict]]:
    if batch_size <= 1:
        return [[r] for r in kb_rows]

    batches: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0

    for row in kb_rows:
        r_len = len(row.get("raw_text") or "") + 350
        if current and (len(current) >= batch_size or current_chars + r_len > max_batch_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(row)
        current_chars += r_len

    if current:
        batches.append(current)
    return batches


def materialize_qa_records(kb_row: dict, items: list[GeneratedQAItem]) -> list[dict]:
    records: list[dict] = []
    type_counter: dict[str, int] = defaultdict(int)

    for item in items:
        qtype = item.question_type
        type_counter[qtype] += 1
        suffix = qtype if type_counter[qtype] == 1 else f"{qtype}_{type_counter[qtype]}"
        qa_id = f"{kb_row['chunk_id']}__{suffix}"

        records.append(
            {
                "qa_id": qa_id,
                "chunk_id": kb_row["chunk_id"],
                "law_name": kb_row.get("law_name", ""),
                "so_hieu": kb_row.get("so_hieu", ""),
                "linh_vuc": kb_row.get("linh_vuc", ""),
                "article_number": kb_row.get("article_number", ""),
                "dieu_so": kb_row.get("dieu_so"),
                "khoan_so": kb_row.get("khoan_so"),
                "question_type": qtype,
                "answer_type": "yes_no" if qtype == "yes_no" else "free_text",
                "query_style": item.query_style,
                "question": " ".join(item.question.split()),
                "short_answer": " ".join(item.short_answer.split()),
                "answer": item.answer.strip(),
            }
        )
    return records


# ---------------------------------------------------------------------------
# Bước 3: Hậu kiểm tự động (Automated Data QA)
# ---------------------------------------------------------------------------
def _normalize_three_part_answer(answer: str) -> str:
    """Đảm bảo 3 mục chính luôn bắt đầu trên dòng riêng và in đậm chuẩn."""
    ans = answer.strip()
    # Chuẩn hóa trường hợp chưa có dấu ** quanh tiêu đề mục
    ans = re.sub(r"(?<!\*)\b(Kết luận(?:\s+trực tiếp)?)\s*:", r"**\1:**", ans)
    ans = re.sub(r"(?<!\*)\b(Căn cứ pháp lý)\s*:", r"**\1:**", ans)
    ans = re.sub(r"(?<!\*)\b(Giải thích(?:\s+(?:áp dụng|chi tiết))?)\s*:", r"**\1:**", ans)
    # Đảm bảo xuống dòng trước Căn cứ pháp lý và Giải thích
    ans = re.sub(r"\s*(\*\*Căn cứ pháp lý:\*\*)", r"\n\1", ans)
    ans = re.sub(r"\s*(\*\*Giải thích[^*]*:\*\*)", r"\n\1", ans)
    lines = [" ".join(line.split()) for line in ans.splitlines() if line.strip()]
    return "\n".join(lines)


def _normalize_yes_no_short(short_ans: str, full_ans: str) -> Optional[str]:
    low = short_ans.strip().lower().rstrip(".!,;")
    if low in ("có", "co", "đúng", "dung", "vi phạm", "bị phạt"):
        return "Có"
    if low in ("không", "khong", "sai", "không bị phạt", "không vi phạm"):
        return "Không"
    # Suy từ đầu dòng Kết luận nếu short_answer dài hơn 1 từ
    m = re.search(r"\*\*Kết luận[^*]*:\*\*\s*(Có|Không)\b", full_ans, re.IGNORECASE)
    if m:
        return "Có" if m.group(1).lower() == "có" else "Không"
    return None


def validate_and_clean_qa(
    raw_qa_rows: list[dict],
    kb_by_id: dict[str, dict],
) -> tuple[list[dict], dict[str, int]]:
    """Lọc bỏ các mẫu vi phạm quy tắc chất lượng và chuẩn hóa định dạng."""
    clean_rows: list[dict] = []
    reject_reasons: Counter = Counter()
    seen_questions_per_chunk: dict[str, set[str]] = defaultdict(set)

    for row in raw_qa_rows:
        cid = row.get("chunk_id")
        kb = kb_by_id.get(cid)
        if not kb:
            reject_reasons["missing_kb_chunk"] += 1
            continue

        qtype = row.get("question_type")
        question = (row.get("question") or "").strip()
        answer = _normalize_three_part_answer(row.get("answer") or "")
        short_ans = (row.get("short_answer") or "").strip()

        if len(question) < 8 or not answer:
            reject_reasons["empty_or_too_short"] += 1
            continue

        # 1. Kiểm tra điều kiện chế tài
        if qtype == "fine_inquiry" and not kb.get("fine_range"):
            reject_reasons["fine_inquiry_without_fine_range"] += 1
            continue
        if qtype == "prison_inquiry" and not kb.get("prison_range"):
            reject_reasons["prison_inquiry_without_prison_range"] += 1
            continue

        # 2. Chuẩn hóa yes_no
        if qtype == "yes_no":
            norm_yn = _normalize_yes_no_short(short_ans, answer)
            if not norm_yn:
                reject_reasons["invalid_yes_no_short_answer"] += 1
                continue
            row["answer_type"] = "yes_no"
            row["short_answer"] = norm_yn
        else:
            row["answer_type"] = "free_text"

        # 3. Kiểm tra Citation Grounding (phải nhắc tới số Điều hoặc tên văn bản)
        dieu_so = str(kb.get("dieu_so") or "").strip()
        if dieu_so and f"điều {dieu_so}".lower() not in answer.lower():
            reject_reasons["missing_article_citation"] += 1
            continue

        # 4. Kiểm tra đủ cấu trúc 3 phần
        if "**Căn cứ pháp lý:**" not in answer or "**Giải thích" not in answer:
            reject_reasons["missing_3_part_structure"] += 1
            continue

        # 5. Chống rò rỉ từ khóa kỹ thuật của prompt
        if PROMPT_LEAK_PATTERNS.search(answer) or PROMPT_LEAK_PATTERNS.search(question):
            reject_reasons["prompt_keyword_leak"] += 1
            continue

        # 6. Khử trùng câu hỏi trong cùng chunk
        q_norm = re.sub(r"\W+", " ", question.lower()).strip()
        if q_norm in seen_questions_per_chunk[cid]:
            reject_reasons["duplicate_question_in_chunk"] += 1
            continue
        seen_questions_per_chunk[cid].add(q_norm)

        row["answer"] = answer
        clean_rows.append(row)

    return clean_rows, dict(reject_reasons)


# ---------------------------------------------------------------------------
# Bước 4: Stratified Group Split 90/10 theo cấp Điều (0% Data Leakage)
# ---------------------------------------------------------------------------
def stratified_group_split(
    clean_rows: list[dict],
    *,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """
    Chia tập Train / Test theo nhóm `(so_hieu, dieu_so)` (nếu không có dieu_so thì dùng `chunk_id`),
    phân tầng theo `linh_vuc` để đảm bảo:
    - 0% trùng `chunk_id` hoặc trùng cùng 1 Điều luật giữa Train và Test.
    - Tỷ lệ các lĩnh vực pháp luật ở Test đồng đều với Train.
    """
    groups_by_domain: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in clean_rows:
        domain = str(row.get("linh_vuc") or "other")
        so_hieu = str(row.get("so_hieu") or "")
        dieu_so = str(row.get("dieu_so") or "")
        group_key = f"{so_hieu}__dieu_{dieu_so}" if dieu_so else str(row["chunk_id"])
        groups_by_domain[domain][group_key].append(row)

    rng = random.Random(seed)
    train_rows: list[dict] = []
    test_rows: list[dict] = []

    for domain in sorted(groups_by_domain.keys()):
        domain_groups = list(groups_by_domain[domain].items())
        rng.shuffle(domain_groups)
        n_test_groups = max(1, round(len(domain_groups) * test_ratio)) if len(domain_groups) >= 5 else 0
        for idx, (_, rows) in enumerate(domain_groups):
            if idx < n_test_groups:
                test_rows.extend(rows)
            else:
                train_rows.extend(rows)

    return train_rows, test_rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def finalize_dataset(
    raw_qa_path: Path,
    kb_by_id: dict[str, dict],
    output_dir: Path,
    *,
    test_ratio: float,
    seed: int,
    logger: logging.Logger,
) -> dict:
    raw_rows = load_jsonl(raw_qa_path)
    clean_rows, rejected = validate_and_clean_qa(raw_qa_rows=raw_rows, kb_by_id=kb_by_id)
    train_rows, test_rows = stratified_group_split(clean_rows, test_ratio=test_ratio, seed=seed)

    all_clean_path = output_dir / "all_qa.jsonl"
    train_path = output_dir / "train.jsonl"
    test_path = output_dir / "test.jsonl"
    stats_path = output_dir / "qa_stats.json"

    write_jsonl(clean_rows, all_clean_path)
    write_jsonl(train_rows, train_path)
    write_jsonl(test_rows, test_path)

    # Kiểm chứng chống Data Leakage
    train_chunks = {r["chunk_id"] for r in train_rows}
    test_chunks = {r["chunk_id"] for r in test_rows}
    overlap_chunks = len(train_chunks & test_chunks)

    yn_counter = Counter(r["short_answer"] for r in clean_rows if r["answer_type"] == "yes_no")
    style_counter = Counter(r.get("query_style") for r in clean_rows)
    qtype_counter = Counter(r.get("question_type") for r in clean_rows)

    short_style_words = [
        len(r["question"].split())
        for r in clean_rows
        if r.get("query_style") == "short_colloquial"
    ]
    all_words = [len(r["question"].split()) for r in clean_rows]

    stats = {
        "raw_qa_count": len(raw_rows),
        "clean_qa_count": len(clean_rows),
        "pass_rate_pct": round(100.0 * len(clean_rows) / max(1, len(raw_rows)), 2),
        "rejected_reasons": rejected,
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "chunk_overlap_between_train_test": overlap_chunks,
        "by_question_type": dict(qtype_counter),
        "by_query_style": dict(style_counter),
        "yes_no_distribution": dict(yn_counter),
        "question_word_length": {
            "overall_median": int(median(all_words)) if all_words else 0,
            "short_colloquial_median": int(median(short_style_words)) if short_style_words else 0,
        },
        "by_domain": dict(Counter(r.get("linh_vuc") for r in clean_rows)),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "Hau kiem & Chia tap: raw=%d -> clean=%d (%.1f%%) | train=%d | test=%d | overlap=%d",
        len(raw_rows),
        len(clean_rows),
        stats["pass_rate_pct"],
        len(train_rows),
        len(test_rows),
        overlap_chunks,
    )
    logger.info(
        "Phan bo: qtype=%s | style=%s | yes_no=%s",
        dict(qtype_counter),
        dict(style_counter),
        dict(yn_counter),
    )
    return stats


# ---------------------------------------------------------------------------
# Worker xử lý 1 batch (hỗ trợ chạy tuần tự hoặc song song nhiều luồng)
# ---------------------------------------------------------------------------
def process_one_batch(
    b_idx: int,
    total_batches: int,
    batch: list[dict],
    *,
    client,
    model_name: str,
    temperature: float,
    retries: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    write_lock: threading.Lock,
    raw_out_file,
    done_log_file,
    logger: logging.Logger,
) -> tuple[int, int, int]:
    """Trả về (ok_chunks, err_chunks, generated_qa_count)."""
    ok_chunks = 0
    err_chunks = 0
    qa_count = 0
    missing_chunks: list[dict] = []

    if len(batch) == 1:
        missing_chunks = batch
    else:
        try:
            mapped, used_model = generate_batch_qa(
                client,
                model_name,
                batch,
                temperature=temperature,
                cooldown_until=cooldown_until,
                cooldown_lock=cooldown_lock,
                max_retries=retries,
                logger=logger,
            )
            records_to_write: list[dict] = []
            done_cids: list[str] = []

            for kb_row in batch:
                cid = kb_row["chunk_id"]
                if cid in mapped and mapped[cid]:
                    recs = materialize_qa_records(kb_row, mapped[cid])
                    records_to_write.extend(recs)
                    done_cids.append(cid)
                    ok_chunks += 1
                    qa_count += len(recs)
                else:
                    missing_chunks.append(kb_row)

            if records_to_write:
                with write_lock:
                    for rec in records_to_write:
                        raw_out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raw_out_file.flush()
                    for cid in done_cids:
                        done_log_file.write(cid + "\n")
                    done_log_file.flush()

            logger.info(
                "[Batch %d/%d] [OK] %d/%d ban ghi -> +%d Q&A (%s)",
                b_idx,
                total_batches,
                len(done_cids),
                len(batch),
                len(records_to_write),
                used_model,
            )
        except Exception as exc:
            low_err = str(exc).lower()
            if any(tok in low_err for tok in ("api_key_invalid", "401", "permission_denied")):
                raise
            logger.warning(
                "[Batch %d/%d] Loi batch (%s) -> fallback goi le tung ban ghi.",
                b_idx,
                total_batches,
                str(exc).splitlines()[0][:90],
            )
            missing_chunks = batch

    # Fallback gọi lẻ cho bản ghi bị sót hoặc khi batch_size=1
    for kb_row in missing_chunks:
        cid = kb_row["chunk_id"]
        try:
            items, used_model = generate_single_qa(
                client,
                model_name,
                kb_row,
                temperature=temperature,
                cooldown_until=cooldown_until,
                cooldown_lock=cooldown_lock,
                max_retries=retries,
                logger=logger,
            )
            recs = materialize_qa_records(kb_row, items)
            with write_lock:
                for rec in recs:
                    raw_out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                raw_out_file.flush()
                done_log_file.write(cid + "\n")
                done_log_file.flush()
            ok_chunks += 1
            qa_count += len(recs)
            logger.info("[Batch %d/%d] [OK-SINGLE] %s -> +%d Q&A (%s)", b_idx, total_batches, cid, len(recs), used_model)
        except Exception as exc:
            err_chunks += 1
            logger.error("[Batch %d/%d] [ERR] %s -> %s", b_idx, total_batches, cid, str(exc).splitlines()[0][:120])
            low_err = str(exc).lower()
            if any(tok in low_err for tok in ("api_key_invalid", "401", "permission_denied")):
                raise

    return ok_chunks, err_chunks, qa_count


# ---------------------------------------------------------------------------
# CLI & Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Giai doan 4: Sinh du lieu Q&A phap ly da phong cach (ho tro micro-batch + da luong)"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="File legal_kb.jsonl dau vao (mac dinh: data/structured/legal_kb.jsonl)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATASET_DIR,
        help="Thu muc xuat dataset (mac dinh: data/dataset)",
    )
    parser.add_argument(
        "--sampling",
        choices=("stratified", "all"),
        default="stratified",
        help="Chien luoc chon chunk: stratified (100%% co che tai + mau dai dien quy dinh chung) hoac all",
    )
    parser.add_argument(
        "--non-penalty-cap",
        type=int,
        default=500,
        help="So ban ghi quy dinh chung toi da lay them trong che do stratified (mac dinh: 500)",
    )
    parser.add_argument(
        "--so-hieu",
        default=None,
        help="Chi lọc va sinh Q&A cho 1 van ban cu the (vi du: 168/2024/NĐ-CP)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Gioi han so ban ghi legal_kb xu ly trong lan chay nay (vi du --limit 12 de chay Pilot)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="So ban ghi gom trong 1 lan goi LLM (mac dinh: 4; dat 1 neu muon goi le)",
    )
    parser.add_argument(
        "--max-batch-chars",
        type=int,
        default=8000,
        help="Gioi han tong ky tu raw_text moi batch de khong bi cat output token (mac dinh: 8000)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="So luong goi song song nhieu batch cung luc (mac dinh: 1 an toan cho Free Tier; tang 2-4 neu quota cao)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Ten model Gemini (mac dinh doc tu .env hoac {DEFAULT_MODEL})",
    )
    parser.add_argument("--temperature", type=float, default=0.3, help="Temperature sinh Q&A (mac dinh: 0.3)")
    parser.add_argument("--delay", type=float, default=1.0, help="Thoi gian nghi giua cac batch (giay)")
    parser.add_argument("--retries", type=int, default=2, help="So lan thu lai khi loi mang/503")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="Ty le tap test.jsonl (mac dinh: 0.10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed co dinh cho sampling & split")
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Khong goi API, chi chay lai hau kiem Data QA & chia train/test tu all_qa_raw.jsonl hien co",
    )
    parser.add_argument("--force", action="store_true", help="Xoa checkpoint cu va chay lai tu dau")
    parser.add_argument("--verbose", action="store_true", help="Bat debug log")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)

    input_path = args.input if args.input.is_absolute() else (BASE_DIR / args.input)
    output_dir = args.output_dir if args.output_dir.is_absolute() else (BASE_DIR / args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        logger.error("Khong tim thay file dau vao: %s", input_path)
        return 1

    kb_rows = load_jsonl(input_path)
    if args.so_hieu:
        kb_rows = [r for r in kb_rows if str(r.get("so_hieu", "")).upper() == args.so_hieu.strip().upper()]
    kb_by_id = {r["chunk_id"]: r for r in load_jsonl(input_path) if "chunk_id" in r}

    raw_qa_path = output_dir / "all_qa_raw.jsonl"
    done_log_path = output_dir / "_processed_chunks.txt"

    if args.finalize_only:
        if not raw_qa_path.exists():
            logger.error("Chua co file %s de finalize.", raw_qa_path)
            return 1
        finalize_dataset(
            raw_qa_path,
            kb_by_id,
            output_dir,
            test_ratio=args.test_ratio,
            seed=args.seed,
            logger=logger,
        )
        return 0

    load_env_file(ENV_FILE)
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        logger.error("Chua cau hinh GEMINI_API_KEY hop le trong %s", ENV_FILE)
        return 1

    try:
        from google import genai
    except ImportError:
        logger.error("Chua cai thu vien `google-genai`. Hay chay: pip install google-genai pydantic")
        return 1

    model_name = args.model or (os.environ.get("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL

    if args.force:
        for p in (raw_qa_path, done_log_path):
            if p.exists():
                p.unlink()

    target_rows = select_target_kb_records(
        kb_rows,
        sampling=args.sampling,
        non_penalty_cap=args.non_penalty_cap,
        seed=args.seed,
    )
    done_ids = load_processed_chunk_ids(raw_qa_path, done_log_path)
    pending_rows = [r for r in target_rows if r["chunk_id"] not in done_ids]

    if args.limit is not None:
        pending_rows = pending_rows[: max(0, args.limit)]

    batches = build_batches(pending_rows, max(1, args.batch_size), max(2000, args.max_batch_chars))
    workers = max(1, args.workers)

    logger.info(
        "Target=%d ban ghi (sampling=%s) | Da xong=%d | Se xu ly=%d ban ghi (%d batches, batch_size=%d, workers=%d) | Model=%s",
        len(target_rows),
        args.sampling,
        len(done_ids),
        len(pending_rows),
        len(batches),
        args.batch_size,
        workers,
        model_name,
    )

    if pending_rows:
        client = genai.Client(api_key=api_key)
        cooldown_until: dict[str, float] = {}
        cooldown_lock = threading.Lock()
        write_lock = threading.Lock()

        total_ok = 0
        total_err = 0
        total_new_qa = 0

        try:
            with raw_qa_path.open("a", encoding="utf-8") as raw_f, done_log_path.open("a", encoding="utf-8") as done_f:
                if workers == 1:
                    for b_idx, batch in enumerate(batches, start=1):
                        ok_c, err_c, n_qa = process_one_batch(
                            b_idx,
                            len(batches),
                            batch,
                            client=client,
                            model_name=model_name,
                            temperature=args.temperature,
                            retries=args.retries,
                            cooldown_until=cooldown_until,
                            cooldown_lock=cooldown_lock,
                            write_lock=write_lock,
                            raw_out_file=raw_f,
                            done_log_file=done_f,
                            logger=logger,
                        )
                        total_ok += ok_c
                        total_err += err_c
                        total_new_qa += n_qa
                        if b_idx < len(batches) and args.delay > 0:
                            time.sleep(args.delay)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futures = {
                            pool.submit(
                                process_one_batch,
                                b_idx,
                                len(batches),
                                batch,
                                client=client,
                                model_name=model_name,
                                temperature=args.temperature,
                                retries=args.retries,
                                cooldown_until=cooldown_until,
                                cooldown_lock=cooldown_lock,
                                write_lock=write_lock,
                                raw_out_file=raw_f,
                                done_log_file=done_f,
                                logger=logger,
                            ): b_idx
                            for b_idx, batch in enumerate(batches, start=1)
                        }
                        for fut in as_completed(futures):
                            ok_c, err_c, n_qa = fut.result()
                            total_ok += ok_c
                            total_err += err_c
                            total_new_qa += n_qa
        except KeyboardInterrupt:
            logger.warning("Da dung theo yeu cau nguoi dung (Ctrl+C). Tien do da duoc luu checkpoint.")

        logger.info("Phien sinh Q&A: ok_chunks=%d | err_chunks=%d | new_qa=%d", total_ok, total_err, total_new_qa)

    # Luôn chạy hậu kiểm & cập nhật all_qa.jsonl, train.jsonl, test.jsonl, qa_stats.json
    if raw_qa_path.exists() and raw_qa_path.stat().st_size > 0:
        finalize_dataset(
            raw_qa_path,
            kb_by_id,
            output_dir,
            test_ratio=args.test_ratio,
            seed=args.seed,
            logger=logger,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
