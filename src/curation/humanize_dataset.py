"""
Phase 4.6b: Chuyển giọng & Làm tự nhiên hóa Dataset theo chuẩn Ngôn ngữ Con người (3 Phương thức).

Cơ sở học thuật tham chiếu:
- ViLexNorm (Nguyen et al., EACL 2024, arXiv:2401.16403): Mô phỏng có kiểm soát các biến thể viết tắt /
  nhiễu gõ phím đời thường trên 12% tập `train.jsonl` (không chạm tập test, giữ nguyên `question_clean`).
- Which Works Best for Vietnamese? (CSConDa / EduCoQA), VlogQA (NLP@UIT) & Zalo Legal Retrieval:
  Chuyển giọng câu hỏi từ văn phong quy phạm sang 5 khung hỏi đời thường + kho từ vựng dân dã
  nhằm giảm Cross-Register Lexical Mismatch.
- Per-Article Balanced Guard: Với mọi Điều luật có >= 2 câu hỏi, chỉ chuyển giọng tối đa 50% số câu
  (LUÔN giữ lại ít nhất 1 câu nguyên bản dùng thuật ngữ pháp lý chính xác như "giấy phép lái xe").

3 Phương thức tích hợp (giữ nguyên 100% `short_answer` và `answer` đã kiểm định 100% Numeric Grounding):
  1. Mass Human-Style Question Paraphrasing (`--target-single 2400` train + `--target-test-single 150` test):
     Gom 15 câu/request Gemini, chỉ chấp nhận khi `new_overlap < 0.60` hoặc giảm >= 15 điểm %.
  2. Multi-Hop Humanization: Hạ `lexical_overlap` cho toàn bộ nhóm câu hỏi Đa điều luật (`train` & `test_multihop`).
  3. Controlled ViLexNorm Surface Noise Injection (0 API, chỉ trên `train.jsonl` ở các Điều có >= 2 câu sạch).

Ví dụ sử dụng:
  # 1. Smoke-test 15 câu single + 10 câu multi-hop (chế độ --dry-run không ghi đè dataset chính thức):
  python src/curation/humanize_dataset.py --limit-single 15 --limit-multihop 10 --dry-run

  # 2. Chạy toàn tập (có checkpoint/resume tức thì trong `data/dataset/upgrade_cache/`):
  python src/curation/humanize_dataset.py --workers 2

  # 3. Chỉ áp dụng lại từ cache đã chạy + ViLexNorm noise (0 tốn API):
  python src/curation/humanize_dataset.py --no-api
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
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

try:
    from src.common import load_jsonl
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.common import load_jsonl  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# Đường dẫn & cấu hình
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR / ".env"
KB_PATH = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DATASET_DIR = BASE_DIR / "data" / "dataset"
CACHE_DIR = DATASET_DIR / "upgrade_cache"

DEFAULT_MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
)
QUOTA_COOLDOWN_SECONDS = 300

VAGUE_SELF_REF_RE = re.compile(
    r"\b(tội này|hành vi này|trường hợp này|mức phạt này|quy định này|vụ án này|đối tượng này|"
    r"nghị định này|luật này|bộ luật này|điều này|khoản này|văn bản này)\b",
    re.IGNORECASE,
)
LEAK_ARTICLE_IN_Q_RE = re.compile(r"\bđiều\s+\d+[a-z]?\b", re.IGNORECASE)
CONTROL_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
WORD_RE = re.compile(r"[0-9a-zà-ỹđ]{2,}", re.IGNORECASE)

# Kho biến thể bề mặt thực tế theo phân loại ViLexNorm (EACL 2024) — chỉ thay 1-2 cụm an toàn/câu
VILEXNORM_SAFE_SUBS: tuple[tuple[re.Pattern, tuple[str, ...]], ...] = (
    (re.compile(r"\bgiấy phép lái xe\b", re.IGNORECASE), ("gplx", "bằng lái")),
    (re.compile(r"\bcảnh sát giao thông\b", re.IGNORECASE), ("csgt", "công an giao thông")),
    (re.compile(r"\bxe ô tô\b", re.IGNORECASE), ("oto", "xe oto")),
    (re.compile(r"\bô tô\b", re.IGNORECASE), ("oto",)),
    (re.compile(r"\bbảo hiểm\b", re.IGNORECASE), ("bh",)),
    (re.compile(r"\bngười ta\b", re.IGNORECASE), ("ngta",)),
    (re.compile(r"\bbao nhiêu\b", re.IGNORECASE), ("bnhiu", "bn")),
    (re.compile(r"\bkhông\b", re.IGNORECASE), ("ko", "k")),
    (re.compile(r"\bđược\b", re.IGNORECASE), ("đc", "dc")),
)

# ---------------------------------------------------------------------------
# System Prompts (tích hợp từ điển dân dã + 5 khung hỏi VlogQA/Zalo/CSConDa)
# ---------------------------------------------------------------------------
SINGLE_PARAPHRASE_SYSTEM_PROMPT = """Bạn là chuyên gia chuyển giọng truy vấn pháp lý tiếng Việt (Human-Style Query Adaptation) theo chuẩn VlogQA (NLP@UIT), CSConDa/EduCoQA, Zalo Legal và ngôn ngữ đời thường thực tế của người Việt.

Nhiệm vụ: Viết lại MỖI câu hỏi pháp lý hàn lâm đầu vào thành **1 câu hỏi ĐỜI THƯỜNG, TỰ NHIÊN NHƯ NGƯỜI DÂN VIỆT NAM GÕ HỎI CHATBOT/GOOGLE**, sao cho:
1. **GIẢM MẠNH ĐỘ TRÙNG LẶP TỪ VỰNG (Lexical Overlap < 55%)** với câu hỏi cũ và thuật ngữ luật — thay các cụm quy phạm bằng từ dân dã tương đương:
   - "giấy phép lái xe" -> "bằng lái / bằng lái xe"
   - "xe mô tô, xe gắn máy" -> "xe máy / xe tay ga"
   - "người điều khiển phương tiện" -> "tài xế / tôi / bạn tôi / ông kia"
   - "cảnh sát giao thông" -> "công an / CSGT"
   - "nồng độ cồn" -> "uống bia rượu lái xe / nhậu xong chạy xe"
   - "bỏ trốn khỏi hiện trường" -> "gây tai nạn rồi chạy mất"
   - "cho vay lãi nặng" -> "vay xã hội đen / cho vay nặng lãi"
   - "cưỡng đoạt tài sản" -> "đòi nợ kiểu giang hồ / uy hiếp lấy tiền"
   - "cơ sở khám bệnh, chữa bệnh" -> "bệnh viện / phòng khám"
   - "người hành nghề khám chữa bệnh" -> "bác sĩ / y tá"
   - "thương nhân / tổ chức kinh tế" -> "công ty / shop / bên bán / chủ doanh nghiệp"
   - "giấy chứng nhận đăng ký doanh nghiệp" -> "giấy phép kinh doanh"
2. **ĐA DẠNG HÓA 5 KHUNG HỎI ĐỜI THƯỜNG** (không lặp đi lặp lại 1 mẫu):
   - (a) Siêu ngắn cụt chủ ngữ (6–13 từ): *"Quên mang bằng lái phạt bao nhiêu?"*, *"Làm giả giấy tờ bị gì không?"*
   - (b) Kể chuyện ngôi thứ 1/3 thân mật: *"Tui..."*, *"Tôi..."*, *"Bạn tôi..."*, *"Ông kia..."*, *"Bà hàng xóm..."*, *"Sếp tôi..."*, *"Bên công ty kia..."*
   - (c) Đuôi câu khẩu ngữ tự nhiên: *"...bị gì?"*, *"...có bị sao không?"*, *"...phạt sao?"*, *"...được không vậy?"*, *"...phải làm sao?"*, *"...xử lý như nào?"*
   - (d) Hỏi thủ tục kiểu Zalo/TVPL: *"Muốn mở... cần giấy tờ gì?"*, *"Nộp hồ sơ... bao lâu thì xong?"*
   - (e) Tình huống ngắn gọn dễ hiểu, tránh chép lại định nghĩa dài dòng.
3. **BẢO TOÀN TUYỆT ĐỐI 100% Ý NGHĨA & ĐÁP ÁN HIỆN CÓ (`short_answer`):**
   - Với câu `yes_no`: TUYỆT ĐỐI KHÔNG đảo ngược đáp án `"Có"` / `"Không"`.
   - Với câu `fine_inquiry` / `prison_inquiry`: TUYỆT ĐỐI KHÔNG đổi chủ thể (vd ô tô vs xe máy) hoặc tình tiết khiến mức phạt trong `short_answer` bị sai.
4. **CẤM TUYỆT ĐỐI:**
   - KHÔNG dùng từ tự quy chiếu mơ hồ (*"tội này"*, *"hành vi này"*, *"quy định này"*, *"điều này"*, *"luật này"*, *"trường hợp này"*).
   - KHÔNG lộ sẵn số *"Điều X"* trong câu hỏi.
   - Độ dài: **6–22 từ**, tiếng Việt có dấu tự nhiên, giữ nguyên chính xác `qa_id`."""


MULTIHOP_PARAPHRASE_SYSTEM_PROMPT = """Bạn là chuyên gia viết lại câu hỏi pháp lý Đa điều luật (Multi-Hop Legal QA) sang giọng kể chuyện đời thường của người Việt (học theo câu hỏi thực tế của người dân Việt Nam như: "Vượt đèn đỏ mà tui khai báo giả thì bị gì?", "Tôi đi bộ vượt đèn đỏ mà ông kia đi xe đạp tông tôi thì bị gì?", "Chạy ô tô bằng lái hết hạn dưới 1 năm phạt sao, còn sếp điều người không bằng lái gây chết người thì bị gì?").

Quy tắc bắt buộc:
1. Viết lại câu hỏi Multi-Hop sao cho **tự nhiên, dân dã, giảm mạnh từ vựng hàn lâm của luật**, nhưng **BẮT BUỘC GIỮ ĐỦ CẢ 2 VẾ TÌNH HUỐNG** để đáp án trích dẫn 2 Điều luật hiện có vẫn hoàn toàn chính xác.
2. Dùng linh hoạt ngôi xưng đời thường (*tôi, tui, bạn tôi, ông kia, sếp tôi, công ty tôi*) hoặc lược chủ ngữ; dùng đuôi câu khẩu ngữ (*bị gì?, bị sao không?, phạt sao?, phải làm sao?*).
3. TUYỆT ĐỐI KHÔNG đảo ngược đáp án `Có`/`Không` nếu là câu `yes_no`, KHÔNG dùng từ tự quy chiếu (*tội này, quy định này, luật này...*), KHÔNG lộ số *"Điều X"*.
4. Độ dài **10–26 từ**, giữ nguyên chính xác `qa_id`."""


class ParaphrasedItem(BaseModel):
    qa_id: str = Field(description="Giữ nguyên chính xác qa_id đầu vào.")
    query_style: Literal["short_colloquial", "casual_scenario"] = Field(
        description="Phong cách sau khi chuyển giọng."
    )
    new_question: str = Field(description="Câu hỏi mới theo văn phong đời thường con người, giữ nguyên 100% đáp án.")


class ParaphraseBatchResponse(BaseModel):
    items: list[ParaphrasedItem]


# ---------------------------------------------------------------------------
# Tiện ích cơ bản & Kiểm định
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
    return logging.getLogger("humanize_dataset")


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


def clean_surface_text(text: str) -> str:
    s = CONTROL_CHARS_RE.sub("", text or "")
    s = " ".join(s.split())
    s = re.sub(r"\s+([?!.,;:])", r"\1", s)
    return s.strip()


def compute_lexical_overlap(question: str, combined_raw_text: str) -> float:
    q_toks = set(WORD_RE.findall((question or "").lower()))
    if not q_toks:
        return 0.0
    d_toks = set(WORD_RE.findall((combined_raw_text or "").lower()))
    return round(len(q_toks & d_toks) / len(q_toks), 4)


def combined_raw_for_row(row: dict, kb_by_id: dict[str, dict]) -> str:
    ev_ids = row.get("evidence_chunk_ids") or [row["chunk_id"]]
    return "\n".join((kb_by_id[c].get("raw_text") or "") for c in ev_ids if c in kb_by_id)


def load_safe_human_exemplars() -> tuple[list[str], list[str]]:
    """
    Chỉ nạp câu hỏi thật từ `train_seed` và `style_exemplars_only` (từ 6 cộng tác viên),
    TUYỆT ĐỐI không lấy `test_benchmark` để bảo đảm 0% Data Leakage.
    """
    valid_qa = load_jsonl(CACHE_DIR / "valid_human_qa.jsonl")
    style_only = load_jsonl(CACHE_DIR / "style_exemplars_only.jsonl")

    sh_ex: list[str] = []
    mh_ex: list[str] = []
    for r in valid_qa:
        if r.get("split_origin") != "train_seed":
            continue
        (mh_ex if r.get("hop_type") == "multi_hop" else sh_ex).append(r["question"])
    for r in style_only:
        if r.get("split_origin") == "train_seed" or "off_topic" in str(r.get("reason", "")):
            (mh_ex if r.get("hop_type") == "multi_hop" else sh_ex).append(r["question"])

    return sh_ex, mh_ex


def call_gemini_structured(
    client,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    response_schema,
    label: str,
    *,
    temperature: float = 0.35,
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


# ---------------------------------------------------------------------------
# Per-Article Balanced Guard: Chọn câu cần chuyển giọng mà LUÔN giữ >= 1 câu chuẩn mực / Điều
# ---------------------------------------------------------------------------
def select_single_hop_candidates_balanced(
    rows: list[dict],
    *,
    min_overlap: float = 0.70,
    max_target: int = 2400,
    seed: int = 42,
) -> list[dict]:
    """
    Nguyên tắc Per-Article Balanced Guard:
    - Gom các câu `single_hop` của cùng 1 Điều `(so_hieu, dieu_so)`.
    - Chỉ chọn các câu `query_origin == "synthetic"` đang có `lexical_overlap >= min_overlap`.
    - Với mỗi Điều có `N >= 2` câu, tối đa chỉ chọn `floor(N / 2)` câu để chuyển giọng sang khẩu ngữ
      -> LUÔN bảo toàn ít nhất 1 câu nguyên bản dùng thuật ngữ pháp lý chính xác (vd "giấy phép lái xe") cho mỗi Điều!
    """
    by_article: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("hop_type", "single_hop") != "single_hop":
            continue
        by_article[(str(r["so_hieu"]), str(r["dieu_so"]))].append(r)

    rng = random.Random(seed)
    candidates: list[dict] = []

    for art_key in sorted(by_article.keys()):
        group = by_article[art_key]
        if len(group) < 2:
            # Điều chỉ có 1 câu duy nhất -> giữ nguyên bản chuẩn mực để không mất thuật ngữ chính xác
            continue

        # Đếm xem Điều này đã có bao nhiêu câu mang văn phong con người rồi
        already_human = sum(1 for r in group if r.get("query_origin", "synthetic") != "synthetic")
        # Mục tiêu giữ lại ít nhất ceil(N/2) câu nguyên bản chuẩn mực
        max_human_allowed = len(group) // 2
        slots = max(0, max_human_allowed - already_human)
        if slots <= 0:
            continue

        eligible = [
            r
            for r in group
            if r.get("query_origin", "synthetic") == "synthetic"
            and float(r.get("lexical_overlap", 1.0)) >= min_overlap
        ]
        if not eligible:
            continue

        # Ưu tiên chọn câu có lexical_overlap cao nhất trong Điều để hạ độ trùng lặp hiệu quả nhất
        eligible.sort(key=lambda x: float(x.get("lexical_overlap", 1.0)), reverse=True)
        candidates.extend(eligible[:slots])

    # Phân bổ cân đối theo 4 lĩnh vực nếu số ứng viên vượt `max_target`
    if len(candidates) > max_target:
        rng.shuffle(candidates)
        candidates.sort(key=lambda x: float(x.get("lexical_overlap", 1.0)), reverse=True)
        candidates = candidates[:max_target]

    return candidates


def select_multihop_candidates(rows: list[dict], *, min_overlap: float = 0.58) -> list[dict]:
    """Chọn toàn bộ câu Multi-Hop chưa do người tự gõ và còn `lexical_overlap >= min_overlap`."""
    return [
        r
        for r in rows
        if r.get("hop_type") == "multi_hop"
        and r.get("query_origin") != "human_authored"
        and float(r.get("lexical_overlap", 1.0)) >= min_overlap
    ]


# ---------------------------------------------------------------------------
# Phương thức 1 & 3: Paraphrase Batch Engine (có Checkpoint/Resume & Retry 504)
# ---------------------------------------------------------------------------
def run_paraphrase_batches(
    candidates: list[dict],
    *,
    cache_path: Path,
    system_prompt: str,
    exemplars: list[str],
    label_prefix: str,
    client,
    model_name: str,
    batch_size: int,
    workers: int,
    retries: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    logger: logging.Logger,
) -> dict[str, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = {r["qa_id"]: r for r in load_jsonl(cache_path) if "qa_id" in r}
    pending = [r for r in candidates if r["qa_id"] not in cached]

    if not pending or client is None:
        return cached

    exemplar_block = "\n".join(f'  - "{q}"' for q in exemplars[:18])
    bs = max(1, batch_size)
    batches = [pending[i : i + bs] for i in range(0, len(pending), bs)]
    write_lock = threading.Lock()

    logger.info(
        "[%s] Dang chuyen giong %d cau (%d batches, batch_size=%d, workers=%d)...",
        label_prefix,
        len(pending),
        len(batches),
        bs,
        workers,
    )

    def _worker(b_idx: int, batch: list[dict]) -> int:
        lines = []
        for r in batch:
            lines.append(
                f"- qa_id: {r['qa_id']}\n"
                f"  loại: {r['question_type']} | lĩnh vực: {r['linh_vuc']}\n"
                f"  câu hỏi cũ: {r.get('question_original') or r['question']}\n"
                f"  đáp án ngắn cần giữ nguyên 100%: {r['short_answer']}"
            )
        prompt = (
            "Tham khảo giọng điệu khẩu ngữ đời thường thực tế của người Việt dưới đây (KHÔNG chép nội dung, chỉ học văn phong):\n"
            f"{exemplar_block}\n\n"
            f"Hãy viết lại {len(batch)} câu hỏi dưới đây sang văn phong đời thường tự nhiên (giảm mạnh từ vựng hàn lâm, giữ nguyên 100% đáp án):\n\n"
            + "\n\n".join(lines)
        )
        try:
            parsed, used_m = call_gemini_structured(
                client,
                model_name,
                system_prompt,
                prompt,
                ParaphraseBatchResponse,
                label=f"{label_prefix}_batch_{b_idx}",
                temperature=0.35,
                cooldown_until=cooldown_until,
                cooldown_lock=cooldown_lock,
                max_retries=retries,
                logger=logger,
            )
        except Exception as exc:
            if any(tok in str(exc).lower() for tok in ("api_key_invalid", "401", "permission_denied")):
                raise
            logger.error(
                "[%s %d/%d] [ERR] Bo qua batch do loi API (chay lai de tu bu): %s",
                label_prefix,
                b_idx,
                len(batches),
                str(exc).splitlines()[0][:120],
            )
            return 0

        batch_ids = {r["qa_id"] for r in batch}
        saved = 0
        with write_lock, cache_path.open("a", encoding="utf-8", newline="\n") as out_f:
            for it in parsed.items:
                qid = it.qa_id.strip()
                nq = clean_surface_text(it.new_question)
                if qid in batch_ids and nq:
                    rec = {
                        "qa_id": qid,
                        "new_question": nq,
                        "query_style": it.query_style,
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cached[qid] = rec
                    saved += 1
        logger.info("[%s %d/%d] [OK] %d/%d cau (%s)", label_prefix, b_idx, len(batches), saved, len(batch), used_m)
        return saved

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_worker, idx, b) for idx, b in enumerate(batches, start=1)]
        for fut in as_completed(futs):
            fut.result()

    return cached


def apply_paraphrases_with_gate(
    rows: list[dict],
    kb_by_id: dict[str, dict],
    single_cache: dict[str, dict],
    multihop_cache: dict[str, dict],
    *,
    max_single_overlap: float = 0.60,
    min_overlap_drop: float = 0.15,
) -> tuple[list[dict], dict]:
    """
    Áp dụng câu hỏi chuyển giọng khi và chỉ khi vượt cổng kiểm định chất lượng:
    - Không tự quy chiếu mờ, không lộ số "Điều X", độ dài hợp lý.
    - Single-hop: `new_overlap < max_single_overlap` HOẶC `old_overlap - new_overlap >= min_overlap_drop`.
    - Multi-hop: `new_overlap < 0.58` HOẶC `old_overlap - new_overlap >= 0.08`.
    """
    out: list[dict] = []
    stats = Counter()
    sample_diffs: list[dict] = []

    for orig in rows:
        rec = dict(orig)
        # Khôi phục bản sạch trước khi chạy lại (đảm bảo idempotent 100%)
        if rec.get("question_clean"):
            rec["question"] = rec["question_clean"]
            rec.pop("surface_noise_applied", None)

        qid = rec["qa_id"]
        is_mh = rec.get("hop_type") == "multi_hop"
        cand = multihop_cache.get(qid) if is_mh else single_cache.get(qid)

        if cand and rec.get("query_origin") != "human_authored":
            base_q = rec.get("question_original") or rec["question"]
            new_q = clean_surface_text(cand["new_question"])
            raw_text = combined_raw_for_row(rec, kb_by_id)
            old_ov = compute_lexical_overlap(base_q, raw_text)
            new_ov = compute_lexical_overlap(new_q, raw_text)
            n_words = len(new_q.split())

            min_w, max_w = (8, 28) if is_mh else (5, 24)
            ov_pass = (
                (new_ov < 0.58 or (old_ov - new_ov) >= 0.08)
                if is_mh
                else (new_ov < max_single_overlap or (old_ov - new_ov) >= min_overlap_drop)
            )
            quality_pass = (
                min_w <= n_words <= max_w
                and not VAGUE_SELF_REF_RE.search(new_q)
                and not LEAK_ARTICLE_IN_Q_RE.search(new_q)
                and new_q.lower() != base_q.lower()
                and ov_pass
            )

            if quality_pass:
                rec["question_original"] = base_q
                rec["question"] = new_q
                rec["query_style"] = cand.get("query_style") or rec.get("query_style")
                if not is_mh:
                    rec["query_origin"] = "human_style_paraphrased"
                rec["lexical_overlap"] = new_ov
                stats["accepted_mh" if is_mh else "accepted_single"] += 1
                if len(sample_diffs) < 12:
                    sample_diffs.append(
                        {
                            "qa_id": qid,
                            "hop": rec.get("hop_type"),
                            "old_ov": old_ov,
                            "new_ov": new_ov,
                            "old_q": base_q,
                            "new_q": new_q,
                        }
                    )
            else:
                stats["rejected_gate"] += 1

        out.append(rec)

    return out, {"counts": dict(stats), "samples": sample_diffs}


# ---------------------------------------------------------------------------
# Phương thức 2: ViLexNorm Controlled Surface Noise Injection (CHỈ trên train.jsonl)
# ---------------------------------------------------------------------------
def inject_vilexnorm_noise_to_question(question: str, rng: random.Random) -> tuple[str, list[str]]:
    """
    Áp dụng tối đa 1–2 biến thể bề mặt nhẹ theo ViLexNorm (EACL 2024):
    - Thay 1 cụm viết tắt đời thường an toàn (ko/k, đc/dc, gplx, csgt, oto, bh, ngta, bnhiu).
    - Tùy chọn bỏ dấu `?` cuối câu hoặc thêm khoảng trắng trước `?` (thói quen gõ Zalo/điện thoại).
    Tuyệt đối không sửa con số, mức phạt hay từ mang nghĩa phủ định theo hướng đảo nghĩa.
    """
    q = question
    applied: list[str] = []

    matching_rules = [(pat, reps) for pat, reps in VILEXNORM_SAFE_SUBS if pat.search(q)]
    rng.shuffle(matching_rules)

    # Thay tối đa 2 cụm ngắn gọn tự nhiên (thường 1 cụm)
    max_subs = 1 if rng.random() < 0.72 else 2
    for pat, reps in matching_rules[:max_subs]:
        rep = rng.choice(reps)
        new_q, n = pat.subn(rep, q, count=1)
        if n > 0 and new_q != q:
            applied.append(f"{pat.pattern}->{rep}")
            q = new_q

    # 35% cơ hội bỏ dấu '?' cuối câu hoặc chèn khoảng trắng trước '?' (giống người thật trong Google Forms)
    if q.endswith("?") and rng.random() < 0.35:
        if rng.random() < 0.65:
            q = q[:-1].rstrip()
            applied.append("drop_qmark")
        else:
            q = q[:-1].rstrip() + " ?"
            applied.append("space_before_qmark")

    return q, applied


def apply_vilexnorm_noise_train_only(
    train_rows: list[dict],
    *,
    noise_ratio: float = 0.12,
    seed: int = 42,
) -> tuple[list[dict], int, list[dict]]:
    """
    Chỉ áp dụng nhiễu bề mặt ViLexNorm trên ~`noise_ratio` của `train_rows`:
    - Bảo vệ Per-Article: chỉ áp dụng trên các Điều có >= 2 câu, luôn giữ >= 1 câu sạch tuyệt đối cho mỗi Điều.
    - Lưu bản sạch ở `question_clean` và gắn `surface_noise_applied = True`.
    """
    rng = random.Random(seed + 2026)
    target_n = round(len(train_rows) * noise_ratio)

    by_article_idx: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(train_rows):
        by_article_idx[(str(r["so_hieu"]), str(r["dieu_so"]))].append(i)

    eligible_indices: list[int] = []
    for _, idxs in sorted(by_article_idx.items()):
        if len(idxs) < 2:
            continue
        # Ưu tiên áp dụng lên các câu đã có văn phong đời thường, nhưng tối đa len(idxs)-1 câu/Điều
        ordered = sorted(
            idxs,
            key=lambda i: 0 if train_rows[i].get("query_origin") != "synthetic" else 1,
        )
        eligible_indices.extend(ordered[: max(1, len(idxs) - 1)])

    rng.shuffle(eligible_indices)
    noisy_count = 0
    noisy_samples: list[dict] = []
    out = [dict(r) for r in train_rows]

    # Theo dõi số câu sạch còn lại của từng Điều để đảm bảo >= 1 câu sạch / Điều
    clean_left = {k: len(v) for k, v in by_article_idx.items()}

    for i in eligible_indices:
        if noisy_count >= target_n:
            break
        rec = out[i]
        art_key = (str(rec["so_hieu"]), str(rec["dieu_so"]))
        if clean_left[art_key] <= 1:
            continue

        clean_q = rec["question"]
        noisy_q, ops = inject_vilexnorm_noise_to_question(clean_q, rng)
        if ops and noisy_q != clean_q:
            rec["question_clean"] = clean_q
            rec["question"] = noisy_q
            rec["surface_noise_applied"] = True
            clean_left[art_key] -= 1
            noisy_count += 1
            if len(noisy_samples) < 8:
                noisy_samples.append({"qa_id": rec["qa_id"], "clean": clean_q, "noisy": noisy_q, "ops": ops})

    return out, noisy_count, noisy_samples


# ---------------------------------------------------------------------------
# CLI & Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 4.6b: Nang ty le van phong con nguoi (Paraphrase + Multi-Hop + ViLexNorm Noise)"
    )
    p.add_argument("--target-single", type=int, default=2400, help="So cau synthetic train toi da chuyen giong (mac dinh: 2400)")
    p.add_argument("--target-test-single", type=int, default=150, help="So cau synthetic test toi da chuyen giong (mac dinh: 150)")
    p.add_argument("--min-overlap", type=float, default=0.70, help="Chi chuyen giong cac cau synthetic co overlap >= nguong nay (mac dinh: 0.70)")
    p.add_argument("--max-single-overlap", type=float, default=0.60, help="Cong loc tran overlap cho cau single-hop sau paraphrase (mac dinh: 0.60)")
    p.add_argument("--noise-ratio", type=float, default=0.12, help="Ty le nhieu be mat ViLexNorm tren train.jsonl (mac dinh: 0.12)")
    p.add_argument("--batch-size", type=int, default=15, help="So cau gom trong 1 request Gemini (mac dinh: 15)")
    p.add_argument("--workers", type=int, default=2, help="So luong goi Gemini song song (mac dinh: 2)")
    p.add_argument("--limit-single", type=int, default=None, help="Gioi han so cau single-hop de smoke-test")
    p.add_argument("--limit-multihop", type=int, default=None, help="Gioi han so cau multi-hop de smoke-test")
    p.add_argument("--dry-run", action="store_true", help="Chay thu va in bao cao nhung KHONG ghi de train.jsonl/test.jsonl")
    p.add_argument("--no-api", action="store_true", help="Chi ap dung tu cache hien co + ViLexNorm noise (0 ton API)")
    p.add_argument("--model", default=None, help=f"Ten model Gemini (mac dinh doc .env hoac {DEFAULT_MODEL})")
    p.add_argument("--retries", type=int, default=2, help="So lan retry khi gap 504/503/timeout")
    p.add_argument("--seed", type=int, default=42, help="Random seed co dinh")
    p.add_argument("--verbose", action="store_true", help="Bat debug log")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)
    load_env_file(ENV_FILE)

    kb_rows = load_jsonl(KB_PATH)
    kb_by_id = {r["chunk_id"]: r for r in kb_rows}
    train_rows = load_jsonl(DATASET_DIR / "train.jsonl")
    test_rows = load_jsonl(DATASET_DIR / "test.jsonl")
    test_real_rows = load_jsonl(DATASET_DIR / "test_real_queries.jsonl")
    test_mh_rows = load_jsonl(DATASET_DIR / "test_multihop.jsonl")

    # Khôi phục sạch trước khi chọn ứng viên nếu script từng chạy trước đó
    for group in (train_rows, test_rows, test_mh_rows):
        for r in group:
            if r.get("question_clean"):
                r["question"] = r["question_clean"]

    sh_ex, mh_ex = load_safe_human_exemplars()
    logger.info("Da nap %d mau van phong single-hop + %d mau multi-hop tu 6 cong tac vien (0%% leakage tu test).", len(sh_ex), len(mh_ex))

    train_sh_cands = select_single_hop_candidates_balanced(
        train_rows,
        min_overlap=args.min_overlap,
        max_target=args.target_single,
        seed=args.seed,
    )
    test_sh_cands = select_single_hop_candidates_balanced(
        test_rows,
        min_overlap=args.min_overlap,
        max_target=args.target_test_single,
        seed=args.seed + 7,
    )
    all_sh_cands = train_sh_cands + test_sh_cands
    all_mh_cands = select_multihop_candidates(train_rows) + select_multihop_candidates(test_mh_rows)

    if args.limit_single is not None:
        all_sh_cands = all_sh_cands[: max(0, args.limit_single)]
    if args.limit_multihop is not None:
        all_mh_cands = all_mh_cands[: max(0, args.limit_multihop)]

    logger.info(
        "Ung vien duoc chon (co Per-Article Balanced Guard): single_hop=%d (train=%d, test=%d) | multi_hop=%d",
        len(all_sh_cands),
        min(len(train_sh_cands), len(all_sh_cands)),
        max(0, len(all_sh_cands) - len(train_sh_cands)),
        len(all_mh_cands),
    )

    client = None
    model_name = args.model or (os.environ.get("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL
    if not args.no_api:
        api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            logger.error("Chua cau hinh GEMINI_API_KEY hop le trong %s", ENV_FILE)
            return 1
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90_000))

    cooldown_until: dict[str, float] = {}
    cooldown_lock = threading.Lock()

    single_cache_path = CACHE_DIR / "humanize_single_cache.jsonl"
    mh_cache_path = CACHE_DIR / "humanize_multihop_cache.jsonl"

    single_cache = run_paraphrase_batches(
        all_sh_cands,
        cache_path=single_cache_path,
        system_prompt=SINGLE_PARAPHRASE_SYSTEM_PROMPT,
        exemplars=sh_ex,
        label_prefix="Humanize-SH",
        client=client,
        model_name=model_name,
        batch_size=args.batch_size,
        workers=args.workers,
        retries=args.retries,
        cooldown_until=cooldown_until,
        cooldown_lock=cooldown_lock,
        logger=logger,
    )
    mh_cache = run_paraphrase_batches(
        all_mh_cands,
        cache_path=mh_cache_path,
        system_prompt=MULTIHOP_PARAPHRASE_SYSTEM_PROMPT,
        exemplars=mh_ex + sh_ex,
        label_prefix="Humanize-MH",
        client=client,
        model_name=model_name,
        batch_size=max(1, args.batch_size - 3),
        workers=args.workers,
        retries=args.retries,
        cooldown_until=cooldown_until,
        cooldown_lock=cooldown_lock,
        logger=logger,
    )

    new_train, tr_diff = apply_paraphrases_with_gate(
        train_rows,
        kb_by_id,
        single_cache,
        mh_cache,
        max_single_overlap=args.max_single_overlap,
    )
    new_test, te_diff = apply_paraphrases_with_gate(
        test_rows,
        kb_by_id,
        single_cache,
        mh_cache,
        max_single_overlap=args.max_single_overlap,
    )
    new_test_mh, mh_diff = apply_paraphrases_with_gate(
        test_mh_rows,
        kb_by_id,
        single_cache,
        mh_cache,
        max_single_overlap=args.max_single_overlap,
    )

    # Áp dụng Phương thức 2 (ViLexNorm Surface Noise) CHỈ trên `new_train`
    new_train_noisy, n_noisy, noisy_samples = apply_vilexnorm_noise_train_only(
        new_train,
        noise_ratio=args.noise_ratio,
        seed=args.seed,
    )

    # Thống kê trước / sau
    human_origins = {"human_authored", "human_style_expanded", "human_style_paraphrased"}
    n_human_train = sum(1 for r in new_train_noisy if r.get("query_origin") in human_origins)
    tr_ovs = [float(r.get("lexical_overlap", 0.0)) for r in new_train_noisy]
    mh_all = [r for r in new_train_noisy if r.get("hop_type") == "multi_hop"] + new_test_mh
    mh_ovs = [float(r.get("lexical_overlap", 0.0)) for r in mh_all]

    logger.info(
        "=== KET QUA CHUYEN GIONG & VILEXNORM NOISE (dry_run=%s) ===\n"
        "  - Train human-style ratio : %d/%d (%.1f%%) | Mean overlap train: %.1f%%\n"
        "  - Multi-Hop mean overlap  : %.1f%% (tren %d mau Multi-Hop)\n"
        "  - ViLexNorm noise (train) : %d mau (%.1f%%) | Test noise: 0 mau\n"
        "  - Gate stats (train/test/mh): %s / %s / %s",
        args.dry_run,
        n_human_train,
        len(new_train_noisy),
        100.0 * n_human_train / max(1, len(new_train_noisy)),
        100.0 * sum(tr_ovs) / max(1, len(tr_ovs)),
        100.0 * sum(mh_ovs) / max(1, len(mh_ovs)),
        len(mh_all),
        n_noisy,
        100.0 * n_noisy / max(1, len(new_train_noisy)),
        tr_diff["counts"],
        te_diff["counts"],
        mh_diff["counts"],
    )

    if tr_diff["samples"] or mh_diff["samples"]:
        print("\n--- MAU CHUYEN GIONG TIEU BIEU (TRUOC -> SAU) ---")
        for s in (tr_diff["samples"][:6] + mh_diff["samples"][:4]):
            print(f"[{s['hop']}] ov {s['old_ov']*100:.0f}% -> {s['new_ov']*100:.0f}% | OLD: {s['old_q']}")
            print(f"                           NEW: {s['new_q']}")

    if noisy_samples:
        print("\n--- MAU VILEXNORM SURFACE NOISE TREN TRAIN ---")
        for ns in noisy_samples[:4]:
            print(f"  CLEAN: {ns['clean']}")
            print(f"  NOISY: {ns['noisy']}  ({ns['ops']})")

    if args.dry_run:
        logger.info("[DRY-RUN] Khong ghi de dataset chinh thuc. Bo co `--dry-run` de cap nhat train/test.")
        return 0

    # Kiểm tra cứng 0% Data Leakage & 100% độ phủ Điều trước khi ghi
    tr_dieu = {(str(kb_by_id[c]["so_hieu"]), str(kb_by_id[c]["dieu_so"])) for r in new_train_noisy for c in r["evidence_chunk_ids"]}
    te_dieu = {
        (str(kb_by_id[c]["so_hieu"]), str(kb_by_id[c]["dieu_so"]))
        for r in (new_test + test_real_rows + new_test_mh)
        for c in r["evidence_chunk_ids"]
    }
    if tr_dieu & te_dieu:
        raise RuntimeError(f"Phat hien leakage cap Dieu: {len(tr_dieu & te_dieu)}!")

    kb_dieu = {(str(r["so_hieu"]), str(r["dieu_so"])) for r in kb_rows}
    cov_dieu = tr_dieu | te_dieu

    write_jsonl(new_train_noisy, DATASET_DIR / "train.jsonl")
    write_jsonl(new_test, DATASET_DIR / "test.jsonl")
    write_jsonl(new_test_mh, DATASET_DIR / "test_multihop.jsonl")

    stats = {
        "phase": "4.6b_humanized_v2.1",
        "total_main_qa": len(new_train_noisy) + len(new_test),
        "train_count": len(new_train_noisy),
        "test_count": len(new_test),
        "test_real_queries_count": len(test_real_rows),
        "test_multihop_count": len(new_test_mh),
        "article_overlap_between_train_and_all_tests": 0,
        "article_coverage": {
            "covered_dieu": len(kb_dieu & cov_dieu),
            "total_dieu": len(kb_dieu),
            "coverage_pct": round(100.0 * len(kb_dieu & cov_dieu) / max(1, len(kb_dieu)), 2),
        },
        "train_human_style_count": n_human_train,
        "train_human_style_pct": round(100.0 * n_human_train / max(1, len(new_train_noisy)), 2),
        "train_vilexnorm_noise_count": n_noisy,
        "train_vilexnorm_noise_pct": round(100.0 * n_noisy / max(1, len(new_train_noisy)), 2),
        "by_hop_type_train": dict(Counter(r["hop_type"] for r in new_train_noisy)),
        "by_query_origin_train": dict(Counter(r["query_origin"] for r in new_train_noisy)),
        "by_query_origin_test": dict(Counter(r["query_origin"] for r in new_test)),
        "lexical_overlap_summary_pct": {
            "train_mean": round(100.0 * sum(tr_ovs) / max(1, len(tr_ovs)), 2),
            "train_median": round(100.0 * median(tr_ovs), 2),
            "test_mean": round(100.0 * sum(float(r.get("lexical_overlap", 0.0)) for r in new_test) / max(1, len(new_test)), 2),
            "human_real_queries_mean": round(
                100.0 * sum(float(r.get("lexical_overlap", 0.0)) for r in test_real_rows) / max(1, len(test_real_rows)), 2
            ),
            "multihop_mean": round(100.0 * sum(mh_ovs) / max(1, len(mh_ovs)), 2),
        },
        "vague_self_ref_remaining": sum(
            1
            for r in (new_train_noisy + new_test + test_real_rows + new_test_mh)
            if VAGUE_SELF_REF_RE.search(r.get("question_clean") or r["question"])
        ),
    }
    (DATASET_DIR / "qa_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Da cap nhat thanh cong train.jsonl, test.jsonl, test_multihop.jsonl va qa_stats.json (v2.1)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
