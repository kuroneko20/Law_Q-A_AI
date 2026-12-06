"""
Giai đoạn 4.5: Tinh lọc, Chuẩn hóa, Làm giàu & Đảm bảo Độ phủ 100% Điều luật (Data Curation & Enrichment).

Cơ sở học thuật:
- LIMA (Zhou et al., NeurIPS 2023) & AlpaGasus (Chen et al., ICLR 2024): Lọc bỏ mẫu lỗi/nhiễu (tự quy chiếu,
  lệch số liệu gốc, rò rỉ prompt) và chuẩn hóa hình thức câu trả lời.
- DEITA (Liu et al., ICLR 2024): Cân bằng độ đa dạng (Diversity-aware pruning) giảm sự áp đảo cục bộ
  của một bộ luật hoặc nhãn 'Có', đồng thời BẢO VỆ ĐỘ PHỦ (Coverage Guard).
- Authentic Query Adaptation (MS MARCO / Zalo Legal / arXiv:2609.14579): Viết lại (Query Rewriting) các câu hỏi
  dài dòng (>25 từ) hoặc lộ sẵn 'Điều X' sang ngôn ngữ đời thường ngắn gọn.

4 Pha xử lý của `curate_qa.py`:
- Pha A (0 API): Chuẩn hóa 100% tên tiếng Việt có dấu cho 11 bộ luật; lọc mẫu lỗi cứng & lệch con số.
- Pha B (Micro-batch API + Checkpoint): Rà soát toàn bộ 2.614 Điều của 11 bộ luật; tự động sinh bù Q&A
  cho mọi `(so_hieu, dieu_so)` chưa có câu hỏi -> đảm bảo 100% Luật và 100% Điều đều có câu hỏi.
- Pha C (Micro-batch API + Checkpoint): Viết lại các câu hỏi quá dài (>25 từ) hoặc lộ sẵn 'Điều X'
  sang phong cách ngắn gọn đời thường (giữ nguyên đáp án chuẩn đã kiểm định).
- Pha D (0 API): Cân bằng phân bố (luôn giữ >=1 câu cho mọi Điều & mọi Khoản có chế tài) + Group Split 90/10
  theo `(so_hieu, dieu_so)` -> xuất `all_qa.jsonl`, `train.jsonl`, `test.jsonl`, `qa_stats.json`.

Ví dụ sử dụng:
    # Chạy đầy đủ (vừa phủ 100% Điều còn thiếu, vừa viết lại câu dài, hỗ trợ chạy nhiều đợt có checkpoint)
    python src/data/curate_qa.py --workers 2

    # Ưu tiên phủ 100% các Điều còn thiếu trước (bỏ qua bước rewrite để tiết kiệm API)
    python src/data/curate_qa.py --skip-rewrite --fill-batch-size 6 --workers 2

    # Chỉ chạy làm sạch & cân bằng từ dữ liệu hiện có (0 tốn API)
    python src/data/curate_qa.py --no-api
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
# Đường dẫn & cấu hình
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
KB_PATH = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DATASET_DIR = BASE_DIR / "data" / "dataset"
CACHE_DIR = DATASET_DIR / "curation_cache"
ENV_FILE = BASE_DIR / ".env"

DEFAULT_MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
)
QUOTA_COOLDOWN_SECONDS = 300

# Bảng chuẩn hóa tên tiếng Việt có dấu chính thức cho 11 văn bản trong dự án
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

# Các cụm không dấu cần thay thế sạch trong answer / short_answer / question
UNACCENTED_REPLACEMENTS: tuple[tuple[str, str], ...] = (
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

SELF_REF_QUESTION_RE = re.compile(
    r"\b(nghị định này|luật này|bộ luật này|điều này|khoản này|văn bản này)\b",
    re.IGNORECASE,
)
LEAK_ARTICLE_IN_Q_RE = re.compile(r"\bđiều\s+\d+[a-z]?\b", re.IGNORECASE)
PROMPT_LEAK_RE = re.compile(
    r"(raw_text|json đầu vào|bản ghi đầu vào|ngữ cảnh được cung cấp|dữ liệu đầu vào)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Prompts & Pydantic Schemas cho Pha B (Gap Filling) & Pha C (Query Rewriting)
# ---------------------------------------------------------------------------
GAP_FILL_SYSTEM_PROMPT = """Bạn là chuyên gia xây dựng dữ liệu Legal AI Việt Nam theo chuẩn ALQAC, LegalBench (IRAC), RAFT và truy vấn thực tế (MS MARCO / Zalo Legal).

Nhiệm vụ: Với MỖI bản ghi điều luật đầu vào (có `chunk_id` riêng), hãy sinh đúng **2 cặp Q&A ngắn gọn, đời thường, chất lượng cao** để đảm bảo điều luật đó có dữ liệu hỏi–đáp đại diện:
1. 1 câu `yes_no` (`answer_type = "yes_no"`, `short_answer` chỉ được là `"Có"` hoặc `"Không"`):
   - Ưu tiên đặt tình huống ngoại lệ / không áp dụng / sai điều kiện để có đáp án `"Không"` nếu nội dung điều luật cho phép suy luận chắc chắn 100% từ `raw_text` (nhằm cân bằng nhãn). Nếu không có ngoại lệ rõ ràng thì đặt tình huống đáp án `"Có"`.
2. 1 câu thứ hai:
   - Nếu `fine_range` khác null -> sinh `fine_inquiry` (`answer_type = "free_text"`).
   - Ngược lại nếu `prison_range` khác null -> sinh `prison_inquiry` (`answer_type = "free_text"`).
   - Ngược lại -> sinh `statute_lookup` (`answer_type = "free_text"`).

Quy tắc câu hỏi (RẤT QUAN TRỌNG):
- Ngắn gọn **6–16 từ**, ngôn ngữ người dân hỏi thực tế (có thể lược bỏ chủ ngữ kiểu `short_colloquial` hoặc tình huống ngắn `casual_scenario`).
- KHÔNG dùng từ tự quy chiếu ("luật này", "điều này", "khoản này").
- KHÔNG lộ sẵn "Điều X" trong câu hỏi.

Quy tắc câu trả lời (IRAC 3 phần xuống dòng + RAFT Grounded):
- CHỈ dùng thông tin trong `raw_text`, tuyệt đối không bịa con số hay điều luật ngoài văn bản.
- Bắt buộc xuống dòng bằng `\n` giữa 3 phần và ưu tiên trích dẫn ngắn 1 cụm từ nguyên văn trong dấu ngoặc kép `"..."`:
  **Kết luận:** (hoặc **Kết luận trực tiếp:**) ...
  **Căn cứ pháp lý:** [article_number], [law_name].
  **Giải thích áp dụng:** (hoặc **Giải thích chi tiết:**) ...
- TUYỆT ĐỐI dùng đúng Markdown `**...:**` và ký tự xuống dòng `\n`; KHÔNG dùng thẻ HTML (`<b>`, `<br>`), KHÔNG dùng ký tự mũi tên `↵`, và LUÔN ghi rõ `Điều X` trong phần `**Căn cứ pháp lý:**`.
- Giữ nguyên chính xác `chunk_id` của từng bản ghi trong batch."""


REWRITE_SYSTEM_PROMPT = """Bạn là chuyên gia tối ưu hóa truy vấn tìm kiếm pháp lý tiếng Việt (Query Rewriting theo chuẩn Authentic User Queries - MS MARCO / Zalo Legal).

Nhiệm vụ: Viết lại các câu hỏi pháp lý bị quá dài dòng/hàn lâm hoặc bị lộ sẵn số "Điều X" thành câu hỏi **ngắn gọn (6–15 từ), tự nhiên như người dân hỏi ngoài đời thực**, NHƯNG PHẢI GIỮ NGUYÊN 100% Ý NGHĨA CỐT LÕI để câu trả lời (`answer`) và đáp án ngắn (`short_answer`) hiện có vẫn hoàn toàn chính xác.

Quy tắc bắt buộc:
1. Độ dài sau khi viết lại: **6 đến 15 từ** (có thể lược bỏ chủ ngữ hoặc dùng ngôi xưng đời thường "tôi", "mình", "công ty tôi").
2. Xóa bỏ các cụm trích dẫn cứng nhắc như "theo Điều X", "tại khoản Y Điều Z" khỏi câu hỏi (trừ tên văn bản nếu thật sự cần để phân biệt, nhưng ưu tiên diễn đạt theo hành vi thực tế).
3. TUYỆT ĐỐI KHÔNG làm đảo ngược đáp án `"Có"` / `"Không"` của câu hỏi `yes_no`, và KHÔNG làm thay đổi đối tượng/hành vi dẫn tới sai mức phạt trong đáp án sẵn có.
4. Giữ nguyên chính xác `qa_id` của từng câu hỏi."""


class GapQAItem(BaseModel):
    question_type: Literal["yes_no", "fine_inquiry", "prison_inquiry", "statute_lookup"]
    answer_type: Literal["yes_no", "free_text"]
    query_style: Literal["short_colloquial", "casual_scenario", "formal_lookup"]
    question: str
    short_answer: str
    answer: str


class GapSingleResponse(BaseModel):
    qa_items: list[GapQAItem]


class GapBatchGroup(BaseModel):
    chunk_id: str
    qa_items: list[GapQAItem]


class GapBatchResponse(BaseModel):
    chunks: list[GapBatchGroup]


class RewrittenItem(BaseModel):
    qa_id: str = Field(description="Giữ nguyên chính xác qa_id đầu vào.")
    query_style: Literal["short_colloquial", "casual_scenario"] = Field(
        description="Phong cách sau khi rút gọn."
    )
    rewritten_question: str = Field(description="Câu hỏi mới ngắn gọn 6-15 từ, tự nhiên, giữ nguyên đáp án.")


class RewriteBatchResponse(BaseModel):
    items: list[RewrittenItem]


# ---------------------------------------------------------------------------
# Tiện ích cơ bản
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
    return logging.getLogger("curate_qa")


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


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Pha A: Chuẩn hóa tiếng Việt có dấu & Kiểm định chất lượng nghiêm ngặt
# ---------------------------------------------------------------------------
def fix_vietnamese_law_names(text: str) -> str:
    if not text:
        return text
    out = text
    for bad, good in UNACCENTED_REPLACEMENTS:
        out = out.replace(bad, good)
    # Tránh lặp kiểu "Nghị định 168/2024/NĐ-CP (168/2024/NĐ-CP)"
    out = out.replace("Nghị định 168/2024/NĐ-CP (168/2024/NĐ-CP)", "Nghị định 168/2024/NĐ-CP")
    return out


def canonical_law_name(so_hieu: str, fallback: str = "") -> str:
    sh = (so_hieu or "").strip()
    if sh in LAW_CANONICAL_NAMES:
        return LAW_CANONICAL_NAMES[sh]
    return fix_vietnamese_law_names(fallback)


def normalize_three_part_answer(answer: str) -> str:
    ans = fix_vietnamese_law_names(answer.strip())
    # Dọn các ký tự định dạng rác có thể phát sinh từ LLM (HTML bold/break, mũi tên xuống dòng)
    ans = re.sub(r"</?b\s*>", "", ans, flags=re.IGNORECASE)
    ans = re.sub(r"<br\s*/?>", "\n", ans, flags=re.IGNORECASE)
    ans = ans.replace("↵", "\n")
    ans = re.sub(r"(?<!\*)\b(Kết luận(?:\s+trực tiếp)?)\s*:", r"**\1:**", ans)
    ans = re.sub(r"(?<!\*)\b(Căn cứ pháp lý)\s*:", r"**\1:**", ans)
    ans = re.sub(r"(?<!\*)\b(Giải thích(?:\s+(?:áp dụng|chi tiết))?)\s*:", r"**\1:**", ans)
    ans = re.sub(r"\s*(\*\*Căn cứ pháp lý:\*\*)", r"\n\1", ans)
    ans = re.sub(r"\s*(\*\*Giải thích[^*]*:\*\*)", r"\n\1", ans)
    lines = [" ".join(line.split()) for line in ans.splitlines() if line.strip()]
    return "\n".join(lines)


def normalize_yes_no_short(short_ans: str, full_ans: str) -> Optional[str]:
    low = short_ans.strip().lower().rstrip(".!,;")
    if low in ("có", "co", "đúng", "dung"):
        return "Có"
    if low in ("không", "khong", "sai"):
        return "Không"
    m = re.search(r"\*\*Kết luận[^*]*:\*\*\s*(Có|Không)\b", full_ans, re.IGNORECASE)
    if m:
        return "Có" if m.group(1).lower() == "có" else "Không"
    return None


def is_numeric_grounded(short_answer: str, raw_text: str) -> bool:
    nums = re.findall(r"\d+(?:\.\d+)*", short_answer)
    if not nums:
        return True
    raw_nums = {n.lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)*", raw_text)}
    return all((n.lstrip("0") or "0") in raw_nums for n in nums)


def clean_and_filter_records(
    qa_rows: list[dict],
    kb_by_id: dict[str, dict],
) -> tuple[list[dict], dict[str, int]]:
    clean: list[dict] = []
    rejected: Counter = Counter()
    seen_q_global: set[str] = set()

    for orig in qa_rows:
        row = dict(orig)
        cid = row.get("chunk_id")
        kb = kb_by_id.get(cid)
        if not kb:
            rejected["missing_kb_chunk"] += 1
            continue

        so_hieu = str(kb.get("so_hieu") or row.get("so_hieu") or "")
        row["so_hieu"] = so_hieu
        row["linh_vuc"] = kb.get("linh_vuc") or row.get("linh_vuc")
        row["dieu_so"] = kb.get("dieu_so") or row.get("dieu_so")
        row["khoan_so"] = kb.get("khoan_so") if kb.get("khoan_so") is not None else row.get("khoan_so")
        row["article_number"] = kb.get("article_number") or row.get("article_number")
        row["law_name"] = canonical_law_name(so_hieu, row.get("law_name", ""))

        question = " ".join(fix_vietnamese_law_names(row.get("question") or "").split())
        short_ans = " ".join(fix_vietnamese_law_names(row.get("short_answer") or "").split())
        answer = normalize_three_part_answer(row.get("answer") or "")
        qtype = row.get("question_type")

        if len(question) < 8 or not answer:
            rejected["empty_or_too_short"] += 1
            continue

        # Loại câu hỏi tự quy chiếu vô nghĩa ("điều này", "khoản này", "luật này")
        if SELF_REF_QUESTION_RE.search(question):
            rejected["self_referential_question"] += 1
            continue

        if PROMPT_LEAK_RE.search(question) or PROMPT_LEAK_RE.search(answer):
            rejected["prompt_keyword_leak"] += 1
            continue

        if qtype == "fine_inquiry":
            if not kb.get("fine_range"):
                rejected["fine_without_range"] += 1
                continue
            if not is_numeric_grounded(short_ans, kb.get("raw_text", "")):
                rejected["ungrounded_fine_number"] += 1
                continue

        if qtype == "prison_inquiry":
            if not kb.get("prison_range"):
                rejected["prison_without_range"] += 1
                continue
            if not is_numeric_grounded(short_ans, kb.get("raw_text", "")):
                rejected["ungrounded_prison_number"] += 1
                continue

        if qtype == "yes_no":
            yn = normalize_yes_no_short(short_ans, answer)
            if not yn:
                rejected["invalid_yes_no"] += 1
                continue
            row["answer_type"] = "yes_no"
            short_ans = yn
        else:
            row["answer_type"] = "free_text"

        dieu_so = str(row.get("dieu_so") or "").strip()
        if dieu_so and f"điều {dieu_so}".lower() not in answer.lower():
            rejected["missing_article_citation"] += 1
            continue

        if "**Căn cứ pháp lý:**" not in answer or "**Giải thích" not in answer:
            rejected["missing_3_part_structure"] += 1
            continue

        # Khử trùng câu hỏi toàn cục (kèm số hiệu để không xóa nhầm câu giống nhau giữa 2 luật khác nhau)
        q_sig = f"{so_hieu}::{re.sub(r'\\W+', ' ', question.lower()).strip()}"
        if q_sig in seen_q_global:
            rejected["duplicate_question"] += 1
            continue
        seen_q_global.add(q_sig)

        row["question"] = question
        row["short_answer"] = short_ans
        row["answer"] = answer
        clean.append(row)

    return clean, dict(rejected)


# ---------------------------------------------------------------------------
# Helper gọi Gemini API chung (Thread-safe + Model Cooldown)
# ---------------------------------------------------------------------------
def call_gemini_structured(
    client,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    response_schema,
    label: str,
    *,
    temperature: float = 0.25,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    max_retries: int = 2,
    logger: logging.Logger,
):
    from google.genai import types

    all_models = [model_name, *[m for m in FALLBACK_MODELS if m != model_name]]
    now = time.time()
    with cooldown_lock:
        active_models = [m for m in all_models if cooldown_until.get(m, 0.0) <= now]
    models_to_try = active_models if active_models else all_models

    last_err: Optional[Exception] = None
    for current_model in models_to_try:
        for attempt in range(max_retries + 1):
            try:
                resp = client.models.generate_content(
                    model=current_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                )
                parsed = resp.parsed if resp.parsed is not None else response_schema.model_validate_json(resp.text)
                return parsed, current_model
            except Exception as exc:
                last_err = exc
                err_str = str(exc).lower()
                if any(tok in err_str for tok in ("api_key_invalid", "401", "permission_denied")):
                    raise
                if any(tok in err_str for tok in ("429", "resource_exhausted", "quota")):
                    with cooldown_lock:
                        cooldown_until[current_model] = time.time() + QUOTA_COOLDOWN_SECONDS
                    logger.warning("[%s] Het quota (429) -> tam nghi %ds, chuyen model du phong...", current_model, QUOTA_COOLDOWN_SECONDS)
                    break
                if any(tok in err_str for tok in ("503", "500", "timeout", "unavailable")):
                    if attempt < max_retries:
                        wait_s = 2 * (attempt + 1)
                        logger.warning("[%s] Qua tai tam thoi (%s) -> thu lai sau %ds", current_model, label, wait_s)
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


# ---------------------------------------------------------------------------
# Pha B: Full-Article Gap Filling (Đảm bảo 100% Điều trong 11 Luật có Q&A)
# ---------------------------------------------------------------------------
def find_uncovered_representative_chunks(
    kb_rows: list[dict],
    covered_articles: set[tuple[str, str]],
    already_attempted_chunks: set[str],
) -> list[dict]:
    """
    Với mỗi `(so_hieu, dieu_so)` chưa có bất kỳ câu hỏi nào trong bộ Q&A sạch,
    chọn 1 chunk đại diện tốt nhất của Điều đó (ưu tiên có chế tài, sau đó độ dài raw_text).
    """
    by_article: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in kb_rows:
        sh = str(r.get("so_hieu") or "")
        ds = str(r.get("dieu_so") or "")
        if sh and ds:
            by_article[(sh, ds)].append(r)

    reps: list[dict] = []
    for key in sorted(by_article.keys()):
        if key in covered_articles:
            continue
        candidates = by_article[key]
        # Ưu tiên chunk có chế tài, kế đến chunk có nội dung đầy đủ nhất
        candidates.sort(
            key=lambda x: (
                1 if (x.get("has_penalty") or x.get("fine_range") or x.get("prison_range")) else 0,
                len(x.get("raw_text") or ""),
            ),
            reverse=True,
        )
        chosen = next((c for c in candidates if c["chunk_id"] not in already_attempted_chunks), None)
        if chosen is not None:
            reps.append(chosen)
    return reps


def _format_gap_kb_block(kb_row: dict) -> str:
    cid = kb_row["chunk_id"]
    h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:6], 16)
    style = "short_colloquial" if h % 2 == 0 else "casual_scenario"
    law_vi = canonical_law_name(kb_row.get("so_hieu", ""), kb_row.get("law_name", ""))
    return (
        f"=== CHUNK_ID: {cid} ===\n"
        f"- Phong cách ưu tiên: {style}\n"
        f"- Tên văn bản (law_name): {law_vi}\n"
        f"- Điều/Khoản (article_number): {kb_row.get('article_number')}\n"
        f"- Khung phạt tiền (fine_range): {kb_row.get('fine_range')}\n"
        f"- Khung phạt tù (prison_range): {kb_row.get('prison_range')}\n"
        f"- Từ khóa: {kb_row.get('keywords')}\n"
        f"Nội dung gốc (raw_text):\n\"\"\"\n{kb_row.get('raw_text', '')}\n\"\"\""
    )


def _materialize_gap_items(kb_row: dict, items: list[GapQAItem]) -> list[dict]:
    out: list[dict] = []
    law_vi = canonical_law_name(kb_row.get("so_hieu", ""), kb_row.get("law_name", ""))
    counts: dict[str, int] = defaultdict(int)
    for it in items:
        counts[it.question_type] += 1
        suf = it.question_type if counts[it.question_type] == 1 else f"{it.question_type}_{counts[it.question_type]}"
        out.append(
            {
                "qa_id": f"{kb_row['chunk_id']}__fill_{suf}",
                "chunk_id": kb_row["chunk_id"],
                "law_name": law_vi,
                "so_hieu": kb_row.get("so_hieu", ""),
                "linh_vuc": kb_row.get("linh_vuc", ""),
                "article_number": kb_row.get("article_number", ""),
                "dieu_so": kb_row.get("dieu_so"),
                "khoan_so": kb_row.get("khoan_so"),
                "question_type": it.question_type,
                "answer_type": "yes_no" if it.question_type == "yes_no" else "free_text",
                "query_style": it.query_style,
                "question": " ".join(it.question.split()),
                "short_answer": " ".join(it.short_answer.split()),
                "answer": it.answer.strip(),
            }
        )
    return out


def _fill_one_batch(
    b_idx: int,
    total_b: int,
    batch: list[dict],
    *,
    client,
    model_name: str,
    retries: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    write_lock: threading.Lock,
    out_f,
    done_f,
    logger: logging.Logger,
) -> tuple[int, int]:
    ok_c = 0
    new_qa = 0
    missing = []

    if len(batch) == 1:
        missing = batch
    else:
        try:
            prompt = (
                f"Hãy sinh đúng 2 cặp Q&A ngắn gọn cho mỗi bản ghi trong {len(batch)} điều luật dưới đây:\n\n"
                + "\n\n".join(_format_gap_kb_block(r) for r in batch)
            )
            parsed, used_m = call_gemini_structured(
                client,
                model_name,
                GAP_FILL_SYSTEM_PROMPT,
                prompt,
                GapBatchResponse,
                label=f"fill_batch_{b_idx}",
                cooldown_until=cooldown_until,
                cooldown_lock=cooldown_lock,
                max_retries=retries,
                logger=logger,
            )
            mapped = {g.chunk_id.strip(): g.qa_items for g in parsed.chunks if g.chunk_id.strip() and g.qa_items}
            recs_buf: list[dict] = []
            done_cids: list[str] = []
            for r in batch:
                cid = r["chunk_id"]
                if cid in mapped:
                    recs = _materialize_gap_items(r, mapped[cid])
                    recs_buf.extend(recs)
                    done_cids.append(cid)
                    ok_c += 1
                    new_qa += len(recs)
                else:
                    missing.append(r)

            if recs_buf:
                with write_lock:
                    for rec in recs_buf:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    for cid in done_cids:
                        done_f.write(cid + "\n")
                    done_f.flush()

            logger.info("[Fill %d/%d] [OK] %d/%d Dieu -> +%d Q&A (%s)", b_idx, total_b, len(done_cids), len(batch), len(recs_buf), used_m)
        except Exception as exc:
            if any(t in str(exc).lower() for t in ("api_key_invalid", "401", "permission_denied")):
                raise
            logger.warning("[Fill %d/%d] Loi batch (%s) -> fallback goi le.", b_idx, total_b, str(exc).splitlines()[0][:80])
            missing = batch

    for r in missing:
        cid = r["chunk_id"]
        try:
            parsed, used_m = call_gemini_structured(
                client,
                model_name,
                GAP_FILL_SYSTEM_PROMPT,
                "Hãy sinh 2 cặp Q&A cho bản ghi điều luật sau:\n\n" + _format_gap_kb_block(r),
                GapSingleResponse,
                label=cid,
                cooldown_until=cooldown_until,
                cooldown_lock=cooldown_lock,
                max_retries=retries,
                logger=logger,
            )
            recs = _materialize_gap_items(r, parsed.qa_items)
            with write_lock:
                for rec in recs:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                done_f.write(cid + "\n")
                done_f.flush()
            ok_c += 1
            new_qa += len(recs)
            logger.info("[Fill %d/%d] [OK-SINGLE] %s -> +%d Q&A (%s)", b_idx, total_b, cid, len(recs), used_m)
        except Exception as exc:
            logger.error("[Fill %d/%d] [ERR] %s -> %s", b_idx, total_b, cid, str(exc).splitlines()[0][:100])
            if any(t in str(exc).lower() for t in ("api_key_invalid", "401", "permission_denied")):
                raise

    return ok_c, new_qa


# ---------------------------------------------------------------------------
# Pha C: Query Rewriting cho câu hỏi dài (>25 từ) hoặc lộ sẵn 'Điều X'
# ---------------------------------------------------------------------------
def needs_query_rewrite(row: dict, max_words: int = 25) -> bool:
    q = row.get("question") or ""
    if len(q.split()) > max_words:
        return True
    if row.get("question_type") in ("yes_no", "statute_lookup") and LEAK_ARTICLE_IN_Q_RE.search(q):
        return True
    return False


def _rewrite_one_batch(
    b_idx: int,
    total_b: int,
    batch: list[dict],
    *,
    client,
    model_name: str,
    retries: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    write_lock: threading.Lock,
    out_f,
    logger: logging.Logger,
) -> int:
    lines = []
    for r in batch:
        lines.append(
            f"- qa_id: {r['qa_id']}\n"
            f"  loại: {r['question_type']} | văn bản: {r['law_name']}\n"
            f"  câu hỏi cũ: {r['question']}\n"
            f"  đáp án ngắn cần giữ đúng: {r['short_answer']}"
        )
    prompt = (
        f"Hãy viết lại {len(batch)} câu hỏi dưới đây sang dạng ngắn gọn (6–15 từ), tự nhiên, "
        "không lộ số 'Điều X' và giữ nguyên 100% đáp án:\n\n" + "\n\n".join(lines)
    )
    try:
        parsed, used_m = call_gemini_structured(
            client,
            model_name,
            REWRITE_SYSTEM_PROMPT,
            prompt,
            RewriteBatchResponse,
            label=f"rewrite_batch_{b_idx}",
            temperature=0.2,
            cooldown_until=cooldown_until,
            cooldown_lock=cooldown_lock,
            max_retries=retries,
            logger=logger,
        )
        orig_by_id = {r["qa_id"]: r for r in batch}
        saved = 0
        with write_lock:
            for item in parsed.items:
                qid = item.qa_id.strip()
                new_q = " ".join(fix_vietnamese_law_names(item.rewritten_question).split())
                if (
                    qid in orig_by_id
                    and 4 <= len(new_q.split()) <= 24
                    and not SELF_REF_QUESTION_RE.search(new_q)
                    and not LEAK_ARTICLE_IN_Q_RE.search(new_q)
                ):
                    rec = {
                        "qa_id": qid,
                        "rewritten_question": new_q,
                        "query_style": item.query_style,
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    saved += 1
            out_f.flush()
        logger.info("[Rewrite %d/%d] [OK] %d/%d cau duoc rut gon tu nhien (%s)", b_idx, total_b, saved, len(batch), used_m)
        return saved
    except Exception as exc:
        logger.warning("[Rewrite %d/%d] Bo qua batch do loi: %s", b_idx, total_b, str(exc).splitlines()[0][:100])
        if any(t in str(exc).lower() for t in ("api_key_invalid", "401", "permission_denied")):
            raise
        return 0


# ---------------------------------------------------------------------------
# Pha D: DEITA Diversity Balancing (Coverage-Protected) & Group Split 90/10
# ---------------------------------------------------------------------------
def balance_with_coverage_guard(
    clean_rows: list[dict],
    *,
    max_per_article: int = 6,
    seed: int = 42,
) -> list[dict]:
    """
    Cân bằng phân bố theo tinh thần DEITA mà KHÔNG BAO GIỜ làm mất độ phủ của bất kỳ Điều nào:
    - Giữ 100% câu hỏi phạt tiền (`fine_inquiry`), án tù (`prison_inquiry`), và câu `yes_no` nhãn 'Không'.
    - Với các Điều có quá nhiều câu hỏi (> max_per_article, chủ yếu ở BLHS 2015 do nhiều Khoản),
      chỉ tỉa bớt các câu `yes_no` nhãn 'Có' hoặc `statute_lookup` lặp lại, nhưng LUÔN giữ >= 2 câu/Điều.
    """
    by_article: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in clean_rows:
        key = (str(r.get("so_hieu") or ""), str(r.get("dieu_so") or r["chunk_id"]))
        by_article[key].append(r)

    rng = random.Random(seed)
    balanced: list[dict] = []

    for key in sorted(by_article.keys()):
        group = by_article[key]
        if len(group) <= max_per_article:
            balanced.extend(group)
            continue

        # Nhóm ưu tiên giữ tuyệt đối: fine_inquiry, prison_inquiry, yes_no == 'Không'
        must_keep = [
            r
            for r in group
            if r["question_type"] in ("fine_inquiry", "prison_inquiry")
            or (r["question_type"] == "yes_no" and r["short_answer"] == "Không")
        ]
        optional = [r for r in group if r not in must_keep]

        # Ưu tiên câu ngắn gọn `short_colloquial` / `casual_scenario` và không lộ 'Điều X'
        rng.shuffle(optional)
        optional.sort(
            key=lambda r: (
                0 if not LEAK_ARTICLE_IN_Q_RE.search(r["question"]) else 1,
                0 if r.get("query_style") == "short_colloquial" else 1,
                len(r["question"].split()),
            )
        )

        quota_left = max(2 - len(must_keep), max_per_article - len(must_keep))
        balanced.extend(must_keep)
        if quota_left > 0:
            balanced.extend(optional[:quota_left])

    return balanced


def stratified_group_split(
    rows: list[dict],
    *,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    groups_by_domain: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        domain = str(r.get("linh_vuc") or "other")
        sh = str(r.get("so_hieu") or "")
        ds = str(r.get("dieu_so") or "")
        gkey = f"{sh}__dieu_{ds}" if ds else str(r["chunk_id"])
        groups_by_domain[domain][gkey].append(r)

    rng = random.Random(seed)
    train_rows: list[dict] = []
    test_rows: list[dict] = []

    for domain in sorted(groups_by_domain.keys()):
        items = list(groups_by_domain[domain].items())
        rng.shuffle(items)
        n_test = max(1, round(len(items) * test_ratio)) if len(items) >= 5 else 0
        for idx, (_, grp_rows) in enumerate(items):
            if idx < n_test:
                test_rows.extend(grp_rows)
            else:
                train_rows.extend(grp_rows)

    return train_rows, test_rows


def compute_and_save_outputs(
    final_rows: list[dict],
    kb_rows: list[dict],
    rejected_reasons: dict[str, int],
    output_dir: Path,
    *,
    test_ratio: float,
    seed: int,
    logger: logging.Logger,
) -> dict:
    train_rows, test_rows = stratified_group_split(final_rows, test_ratio=test_ratio, seed=seed)

    write_jsonl(final_rows, output_dir / "all_qa.jsonl")
    write_jsonl(train_rows, output_dir / "train.jsonl")
    write_jsonl(test_rows, output_dir / "test.jsonl")

    # Tính độ phủ cấp Điều cho từng bộ luật
    kb_articles_by_law: dict[str, set[str]] = defaultdict(set)
    qa_articles_by_law: dict[str, set[str]] = defaultdict(set)
    for r in kb_rows:
        if r.get("so_hieu") and r.get("dieu_so"):
            kb_articles_by_law[str(r["so_hieu"])].add(str(r["dieu_so"]))
    for r in final_rows:
        if r.get("so_hieu") and r.get("dieu_so"):
            qa_articles_by_law[str(r["so_hieu"])].add(str(r["dieu_so"]))

    coverage_by_law: dict[str, dict] = {}
    total_kb_dieu = 0
    total_cov_dieu = 0
    for sh in sorted(kb_articles_by_law.keys()):
        n_all = len(kb_articles_by_law[sh])
        n_cov = len(kb_articles_by_law[sh] & qa_articles_by_law[sh])
        total_kb_dieu += n_all
        total_cov_dieu += n_cov
        coverage_by_law[sh] = {
            "covered_dieu": n_cov,
            "total_dieu": n_all,
            "coverage_pct": round(100.0 * n_cov / max(1, n_all), 2),
        }

    tr_dieu = {(r.get("so_hieu"), r.get("dieu_so")) for r in train_rows if r.get("dieu_so")}
    te_dieu = {(r.get("so_hieu"), r.get("dieu_so")) for r in test_rows if r.get("dieu_so")}
    yn_counter = Counter(r["short_answer"] for r in final_rows if r["answer_type"] == "yes_no")
    style_counter = Counter(r.get("query_style") for r in final_rows)
    qtype_counter = Counter(r.get("question_type") for r in final_rows)
    all_w = [len(r["question"].split()) for r in final_rows]
    short_w = [len(r["question"].split()) for r in final_rows if r.get("query_style") == "short_colloquial"]

    stats = {
        "phase": "4.5_curated",
        "clean_qa_count": len(final_rows),
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "chunk_overlap_between_train_test": len({r["chunk_id"] for r in train_rows} & {r["chunk_id"] for r in test_rows}),
        "article_overlap_between_train_test": len(tr_dieu & te_dieu),
        "article_coverage": {
            "covered_dieu": total_cov_dieu,
            "total_dieu": total_kb_dieu,
            "coverage_pct": round(100.0 * total_cov_dieu / max(1, total_kb_dieu), 2),
            "by_law": coverage_by_law,
        },
        "rejected_reasons": rejected_reasons,
        "by_question_type": dict(qtype_counter),
        "by_query_style": dict(style_counter),
        "yes_no_distribution": dict(yn_counter),
        "question_word_length": {
            "overall_median": int(median(all_w)) if all_w else 0,
            "short_colloquial_median": int(median(short_w)) if short_w else 0,
            "over_25_words_count": sum(1 for w in all_w if w > 25),
        },
        "unaccented_law_name_remaining": sum(
            1 for r in final_rows if re.search(r"\b(Bo luat|Luat |Nghi dinh)\b", r["answer"])
        ),
        "by_domain": dict(Counter(r.get("linh_vuc") for r in final_rows)),
        "by_law_count": dict(Counter(r.get("so_hieu") for r in final_rows)),
    }
    stats_path = output_dir / "qa_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "=== KET QUA GIAI DOAN 4.5 ===\n"
        "  - Tong mau tinh hoa : %d (train=%d | test=%d | overlap_dieu=%d)\n"
        "  - Do phu cap Dieu   : %d/%d Dieu (%.2f%%) tren %d bo luat\n"
        "  - Loi khong dau con : %d | Cau >25 tu con: %d\n"
        "  - Phan bo Yes/No    : %s",
        len(final_rows),
        len(train_rows),
        len(test_rows),
        stats["article_overlap_between_train_test"],
        total_cov_dieu,
        total_kb_dieu,
        stats["article_coverage"]["coverage_pct"],
        len(coverage_by_law),
        stats["unaccented_law_name_remaining"],
        stats["question_word_length"]["over_25_words_count"],
        dict(yn_counter),
    )
    return stats


# ---------------------------------------------------------------------------
# CLI & Main Orchestrator
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Giai doan 4.5: Tinh loc, chuan hoa, viet lai cau hoi & phu 100%% Dieu luat"
    )
    p.add_argument("--no-api", action="store_true", help="Chi chay lam sach & can bang local (0 ton API)")
    p.add_argument("--skip-fill", action="store_true", help="Bo qua Pha B (sinh bu cac Dieu con thieu)")
    p.add_argument(
        "--retry-uncovered",
        action="store_true",
        help="Cho phep sinh bu lai cac Dieu hien chua co Q&A sach du da tung ghi trong _filled_chunks.txt",
    )
    p.add_argument("--skip-rewrite", action="store_true", help="Bo qua Pha C (viet lai cau hoi dai/lo Dieu)")
    p.add_argument("--fill-batch-size", type=int, default=6, help="So Dieu gom trong 1 request sinh bu (mac dinh: 6)")
    p.add_argument("--rewrite-batch-size", type=int, default=10, help="So cau hoi gom trong 1 request rewrite (mac dinh: 10)")
    p.add_argument("--limit-fill", type=int, default=None, help="Gioi han so Dieu sinh bu trong lan chay nay")
    p.add_argument("--limit-rewrite", type=int, default=None, help="Gioi han so cau hoi rewrite trong lan chay nay")
    p.add_argument("--max-per-article", type=int, default=6, help="Tran so cau hoi toi da tren 1 Dieu khi can bang DEITA (mac dinh: 6)")
    p.add_argument("--workers", type=int, default=2, help="So luong goi API song song (mac dinh: 2)")
    p.add_argument("--model", default=None, help=f"Model Gemini (mac dinh doc .env hoac {DEFAULT_MODEL})")
    p.add_argument("--retries", type=int, default=2, help="So lan retry khi 503/timeout")
    p.add_argument("--test-ratio", type=float, default=0.10, help="Ty le chia tap test (mac dinh: 0.10)")
    p.add_argument("--seed", type=int, default=42, help="Random seed co dinh")
    p.add_argument("--verbose", action="store_true", help="Bat debug log")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)

    if not KB_PATH.exists():
        logger.error("Khong tim thay %s", KB_PATH)
        return 1

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fill_raw_path = CACHE_DIR / "fill_gaps_raw.jsonl"
    fill_done_path = CACHE_DIR / "_filled_chunks.txt"
    rewrite_cache_path = CACHE_DIR / "rewritten_questions.jsonl"

    kb_rows = load_jsonl(KB_PATH)
    kb_by_id = {r["chunk_id"]: r for r in kb_rows if "chunk_id" in r}

    # Nguồn Q&A cơ sở từ Phase 4 (ưu tiên all_qa_raw.jsonl nếu có, fallback train+test)
    base_raw_path = DATASET_DIR / "all_qa_raw.jsonl"
    if base_raw_path.exists():
        base_qa = load_jsonl(base_raw_path)
    else:
        base_qa = load_jsonl(DATASET_DIR / "train.jsonl") + load_jsonl(DATASET_DIR / "test.jsonl")

    # Pha A (lần 1): Làm sạch nguồn hiện có + cache sinh bù đã có để biết chính xác những Điều nào còn thiếu
    combined_raw = base_qa + load_jsonl(fill_raw_path)
    clean_rows, rejected = clean_and_filter_records(combined_raw, kb_by_id)
    covered_articles = {
        (str(r["so_hieu"]), str(r["dieu_so"]))
        for r in clean_rows
        if r.get("so_hieu") and r.get("dieu_so")
    }
    logger.info(
        "[Pha A] Lam sach ban dau: raw=%d -> clean=%d | Dieu da phu=%d",
        len(combined_raw),
        len(clean_rows),
        len(covered_articles),
    )

    if not args.no_api:
        load_env_file(ENV_FILE)
        api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            logger.error("Chua cau hinh GEMINI_API_KEY hop le trong %s", ENV_FILE)
            return 1
        from google import genai

        client = genai.Client(api_key=api_key)
        model_name = args.model or (os.environ.get("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL
        cooldown_until: dict[str, float] = {}
        cooldown_lock = threading.Lock()
        write_lock = threading.Lock()
        workers = max(1, args.workers)

        try:
            # ---------------------------------------------------------------
            # Pha B: Sinh bù các Điều chưa có câu hỏi (Full-Article Coverage)
            # ---------------------------------------------------------------
            if not args.skip_fill:
                attempted_fill: set[str] = set()
                if not args.retry_uncovered and fill_done_path.exists():
                    attempted_fill = {
                        l.strip() for l in fill_done_path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()
                    }
                uncovered_reps = find_uncovered_representative_chunks(kb_rows, covered_articles, attempted_fill)
                if args.limit_fill is not None:
                    uncovered_reps = uncovered_reps[: max(0, args.limit_fill)]

                if uncovered_reps:
                    bs = max(1, args.fill_batch_size)
                    batches = [uncovered_reps[i : i + bs] for i in range(0, len(uncovered_reps), bs)]
                    logger.info(
                        "[Pha B] Sinh bu cho %d Dieu chua co Q&A (%d batches, batch_size=%d, workers=%d, model=%s)",
                        len(uncovered_reps),
                        len(batches),
                        bs,
                        workers,
                        model_name,
                    )
                    with fill_raw_path.open("a", encoding="utf-8") as out_f, fill_done_path.open("a", encoding="utf-8") as done_f:
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            futs = [
                                pool.submit(
                                    _fill_one_batch,
                                    idx,
                                    len(batches),
                                    b,
                                    client=client,
                                    model_name=model_name,
                                    retries=args.retries,
                                    cooldown_until=cooldown_until,
                                    cooldown_lock=cooldown_lock,
                                    write_lock=write_lock,
                                    out_f=out_f,
                                    done_f=done_f,
                                    logger=logger,
                                )
                                for idx, b in enumerate(batches, start=1)
                            ]
                            for fut in as_completed(futs):
                                fut.result()

                    # Nạp lại dữ liệu sạch sau khi sinh bù
                    combined_raw = base_qa + load_jsonl(fill_raw_path)
                    clean_rows, rejected = clean_and_filter_records(combined_raw, kb_by_id)

            # ---------------------------------------------------------------
            # Pha C: Viết lại câu hỏi dài (>25 từ) hoặc lộ sẵn 'Điều X'
            # ---------------------------------------------------------------
            if not args.skip_rewrite:
                existing_rewrites = {r["qa_id"]: r for r in load_jsonl(rewrite_cache_path) if "qa_id" in r}
                # Chỉ rewrite trên tập sau khi đã cân bằng sơ bộ để không tốn API cho câu dư thừa
                preview_balanced = balance_with_coverage_guard(
                    clean_rows,
                    max_per_article=args.max_per_article,
                    seed=args.seed,
                )
                to_rewrite = [
                    r for r in preview_balanced if r["qa_id"] not in existing_rewrites and needs_query_rewrite(r)
                ]
                if args.limit_rewrite is not None:
                    to_rewrite = to_rewrite[: max(0, args.limit_rewrite)]

                if to_rewrite:
                    rbs = max(1, args.rewrite_batch_size)
                    r_batches = [to_rewrite[i : i + rbs] for i in range(0, len(to_rewrite), rbs)]
                    logger.info(
                        "[Pha C] Viet lai %d cau hoi dai/lo Dieu (%d batches, batch_size=%d, workers=%d)",
                        len(to_rewrite),
                        len(r_batches),
                        rbs,
                        workers,
                    )
                    with rewrite_cache_path.open("a", encoding="utf-8") as rw_f:
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            futs = [
                                pool.submit(
                                    _rewrite_one_batch,
                                    idx,
                                    len(r_batches),
                                    b,
                                    client=client,
                                    model_name=model_name,
                                    retries=args.retries,
                                    cooldown_until=cooldown_until,
                                    cooldown_lock=cooldown_lock,
                                    write_lock=write_lock,
                                    out_f=rw_f,
                                    logger=logger,
                                )
                                for idx, b in enumerate(r_batches, start=1)
                            ]
                            for fut in as_completed(futs):
                                fut.result()
        except KeyboardInterrupt:
            logger.warning("Da dung theo yeu cau nguoi dung (Ctrl+C). Mọi batch hoan thanh da luu checkpoint.")

    # Áp dụng cache rewrite (nếu có)
    rewrites_map = {r["qa_id"]: r for r in load_jsonl(rewrite_cache_path) if "qa_id" in r}
    if rewrites_map:
        applied = 0
        for r in clean_rows:
            rw = rewrites_map.get(r["qa_id"])
            if rw and rw.get("rewritten_question"):
                r["question"] = rw["rewritten_question"]
                r["query_style"] = rw.get("query_style") or r.get("query_style")
                applied += 1
        logger.info("Da ap dung %d cau hoi viet lai tu cache.", applied)

    # Pha D: Cân bằng phân bố (Coverage-Protected) + Group Split 90/10
    curated_rows = balance_with_coverage_guard(
        clean_rows,
        max_per_article=args.max_per_article,
        seed=args.seed,
    )
    compute_and_save_outputs(
        curated_rows,
        kb_rows,
        rejected,
        DATASET_DIR,
        test_ratio=args.test_ratio,
        seed=args.seed,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
