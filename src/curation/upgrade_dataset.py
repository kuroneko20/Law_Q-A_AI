"""
Chặng 2 (Phase 4.6): Kiểm định Câu hỏi Con người, Mở rộng Low-Lexical-Overlap & Sinh Multi-Hop QA.

Cơ sở học thuật tham chiếu:
- ViLexNorm (Nguyen et al., EACL 2024, arXiv:2401.16403): Chuẩn hóa chính tả/nhầm dấu nhẹ (Dual-View:
  lưu nguyên `question_raw` để đo độ bền nhiễu và `question` đã sửa typo nhưng giữ nguyên khẩu ngữ).
- Which Works Best for Vietnamese? (CSConDa / EduCoQA) & VlogQA (NLP@UIT) & Zalo Legal Retrieval:
  Mô phỏng 6 đặc trưng khẩu ngữ hỏi đáp đời thường tiếng Việt nhằm giảm Cross-Register Lexical Mismatch.
- LegalBench-RAG (arXiv:2408.10343) & ALQAC: Câu hỏi đa điều luật (`multi_hop`, `evidence_chunk_ids`).
- LIMA (NeurIPS 2023) & AlpaGasus (ICLR 2024): Lọc nghiêm ngặt tự quy chiếu mờ, 100% Numeric Grounding.

4 Pha xử lý (hỗ trợ chạy lẻ từng pha hoặc `--phase all`, có checkpoint/resume trong `data/dataset/upgrade_cache/`):
- Pha 2A (`triage`)  : Kiểm định câu hỏi con người từ `google_forms_responses.csv` (sửa lỗi gõ phím nhẹ,
                       phân loại `on_topic` / `partial_topic` / `off_topic`; câu `off_topic` không gán ép
                       vào `chunk_id` sai mà đưa vào kho `style_exemplars_only` để dạy văn phong).
- Pha 2B (`expand`)  : Dùng câu hỏi thật (`train_seed` + `style_exemplars_only`, 0% leakage từ test) làm
                       few-shot sinh mở rộng câu hỏi đời thường có ràng buộc cứng `lexical_overlap < 0.55`.
- Pha 2C (`multihop`): Dùng `kb_embeddings.npy` (`BAAI/bge-m3`) ghép cặp điều luật liên kết chặt cùng split
                       và sinh bộ câu hỏi Multi-Hop trích dẫn đủ 2 Điều luật.
- Pha 2D (`finalize`): Sửa sạch 7 câu tự quy chiếu mờ, gắn Schema v2.0 tương thích ngược (`evidence_chunk_ids`,
                       `hop_type`, `query_origin`, `lexical_overlap`) và xuất `train.jsonl`, `test.jsonl`,
                       `test_real_queries.jsonl`, `test_multihop.jsonl`, `qa_stats.json`.

Ví dụ sử dụng:
    # Bước 1: Chạy kiểm định 67 câu hỏi con người trước để xem báo cáo triage:
    python src/curation/upgrade_dataset.py --phase triage

    # Bước 2: Chạy toàn bộ quá trình nâng cấp (tự động dùng lại cache triage đã chạy):
    python src/curation/upgrade_dataset.py --phase all --workers 2
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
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

import numpy as np
from pydantic import BaseModel, Field

try:
    from src.common import canonical_law_name, load_jsonl
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.common import canonical_law_name, load_jsonl  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# Đường dẫn & Cấu hình mặc định
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR / ".env"
KB_PATH = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DATASET_DIR = BASE_DIR / "data" / "dataset"
INDEX_DIR = BASE_DIR / "data" / "index"
HUMAN_DIR = BASE_DIR / "data" / "human_review"
CACHE_DIR = DATASET_DIR / "upgrade_cache"

DEFAULT_MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
)
QUOTA_COOLDOWN_SECONDS = 300

# Bộ lọc tự quy chiếu mở rộng (chặn cả 'tội này', 'hành vi này', 'quy định này'...)
VAGUE_SELF_REF_RE = re.compile(
    r"\b(tội này|hành vi này|trường hợp này|mức phạt này|quy định này|vụ án này|đối tượng này|"
    r"nghị định này|luật này|bộ luật này|điều này|khoản này|văn bản này)\b",
    re.IGNORECASE,
)
LEAK_ARTICLE_IN_Q_RE = re.compile(r"\bđiều\s+\d+[a-z]?\b", re.IGNORECASE)
PROMPT_LEAK_RE = re.compile(
    r"(raw_text|json đầu vào|bản ghi đầu vào|ngữ cảnh được cung cấp|dữ liệu đầu vào)",
    re.IGNORECASE,
)
CONTROL_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
WORD_RE = re.compile(r"[0-9a-zà-ỹđ]{2,}", re.IGNORECASE)

BOILERPLATE_SUMMARY_RE = re.compile(
    r"(phạm vi điều chỉnh|đối tượng áp dụng|giải thích từ ngữ|hiệu lực thi hành|"
    r"trách nhiệm thi hành|điều khoản chuyển tiếp|tổ chức thực hiện)",
    re.IGNORECASE,
)

UNACCENTED_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("Luat Trat tu ATDialog...", "Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)."),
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


# ---------------------------------------------------------------------------
# Prompts & Pydantic Schemas cho 4 Pha
# ---------------------------------------------------------------------------
TRIAGE_SYSTEM_PROMPT = """Bạn là chuyên gia thẩm định dữ liệu Legal NLP tiếng Việt theo chuẩn ViLexNorm (EACL 2024), LegalBench (IRAC) và RAFT.

Nhiệm vụ: Với mỗi câu hỏi thực tế do người dân gõ (`raw_question`) gắn với 1 hoặc 2 đoạn điều luật (`raw_text`), hãy thực hiện chính xác 3 việc:

1. CHUẨN HÓA CHÍNH TẢ NHẸ (`cleaned_question` — chuẩn ViLexNorm):
   - CHỈ sửa các lỗi gõ phím, sai chính tả hoặc gõ nhầm dấu thanh rõ ràng (ví dụ: "đẩy đủ" -> "đầy đủ", "Mecedes" -> "Mercedes", "đèn nhá" -> "đèn nháy", xóa khoảng trắng thừa trước dấu `?`, thêm dấu `?` cuối câu nếu thiếu).
   - TUYỆT ĐỐI GIỮ NGUYÊN 100% từ ngữ khẩu ngữ, đại từ thân mật và giọng văn đời thường của người hỏi (ví dụ: giữ nguyên "tui", "ông kia", "bà kia", "bị gì", "bị sao không", "phạt sao", "làm gì làm không", "chạy mất", "xã hội đen", "độn giá"). KHÔNG ĐƯỢC biến câu hỏi thành văn phong hàn lâm!
   - Liệt kê các từ đã sửa chính tả vào `spell_fixes` (để `[]` nếu không sửa từ nào).

2. ĐÁNH GIÁ ĐỘ KHỚP CHỦ ĐỀ (`alignment`):
   - `"on_topic"`: Câu hỏi đúng chủ đề và đoạn `raw_text` cung cấp đủ căn cứ pháp lý trực tiếp để trả lời chính xác (với câu đa điều luật, câu hỏi liên quan hợp lý tới nội dung các đoạn luật được giao).
   - `"partial_topic"`: Câu hỏi có liên quan đúng điều luật đó nhưng người hỏi thêm tình tiết phụ hơi rộng hoặc chỉ mới hỏi 1 vế của cặp điều luật — TUY NHIÊN vẫn trả lời trung thực, chính xác được bằng `raw_text` mà không cần bịa thêm luật khác.
   - `"off_topic"`: Câu hỏi bị TRẬT CHỦ ĐỀ (nhầm hẳn đối tượng/sự việc khác mà `raw_text` không hề quy định, ví dụ điều luật nói về bằng lái nhưng lại hỏi về xây trường học, hoặc hỏi sang tội danh/luật khác không có trong `raw_text`).

3. SINH ĐÁP ÁN CHUẨN IRAC + RAFT (nếu `alignment` là `"on_topic"` hoặc `"partial_topic"`):
   - Chỉ sử dụng thông tin có trong `raw_text` được cung cấp (Zero Hallucination). Nếu câu hỏi có tình tiết giả định vượt ngoài `raw_text` (ở mức `partial_topic`), hãy nêu rõ phạm vi điều luật trong `raw_text` quy định gì và không tự bịa mức phạt của điều luật khác.
   - Phân loại `question_type` hợp lý (`"yes_no"`, `"fine_inquiry"`, `"prison_inquiry"`, `"statute_lookup"`). Nếu `question_type == "yes_no"` thì `short_answer` CHỈ ĐƯỢC là `"Có"` hoặc `"Không"`.
   - `answer` bắt buộc gồm đúng 3 phần xuống dòng bằng `\n` (dùng Markdown `**...:**`, không dùng HTML, ưu tiên trích dẫn ngắn `"..."` nguyên văn từ `raw_text`):
     **Kết luận:** (hoặc **Kết luận trực tiếp:**) ...
     **Căn cứ pháp lý:** [Ghi rõ Điều X (và Điều Y nếu dùng cả 2 đoạn), Tên văn bản có dấu].
     **Giải thích áp dụng:** (hoặc **Giải thích chi tiết:**) ...
   - Nếu `alignment == "off_topic"`, đặt `short_answer = ""` và `answer = ""`."""


LOW_OVERLAP_SYSTEM_PROMPT = """Bạn là chuyên gia xây dựng dữ liệu truy vấn pháp lý đời thường tiếng Việt, kết hợp nghiên cứu ViLexNorm (EACL 2024), VlogQA, CSConDa/EduCoQA và Zalo Legal Retrieval.

Mục tiêu tối thượng: Từ đoạn văn bản luật (`raw_text`), hãy đặt **1 câu hỏi thực tế của người dân Việt Nam** sao cho **ĐỘ TRÙNG LẶP TỪ VỰNG (Lexical Overlap) với `raw_text` THẤP NHẤT (< 50%)** nhưng ý nghĩa pháp lý vẫn khớp chính xác 100% để trả lời bằng `raw_text`!

6 QUY TẮC KHẨU NGỮ ĐỜI THƯỜNG BẮT BUỘC ÁP DỤNG:
1. Đổi thanh ghi từ vựng (Cross-Register Paraphrasing): TUYỆT ĐỐI KHÔNG chép lại các cụm danh từ/động từ hàn lâm trong `raw_text`. Hãy diễn đạt bằng từ dân dã đời sống (ví dụ: thay "dẫn dắt vật nuôi" -> "dắt bò / thả chó", "tổ chức kinh tế" -> "công ty / shop", "bỏ trốn sau tai nạn" -> "tông xe rồi chạy mất", "cưỡng đoạt" -> "đòi nợ thuê dọa nạt", "người hành nghề khám chữa bệnh" -> "bác sĩ").
2. Đa dạng ngôi xưng kể chuyện tự nhiên: Dùng linh hoạt "tôi", "tui", "mình", "bạn tôi", "ông kia", "bà hàng xóm", "sếp tôi", "bên bán", hoặc câu hỏi CỤT CHỦ NGỮ siêu ngắn.
3. Đuôi câu khẩu ngữ tự nhiên: "...có bị sao không?", "...bị gì?", "...phạt bao nhiêu?", "...xử lý sao?", "...được không vậy?", "...phải làm sao?".
4. Giữ tính thiếu dữ kiện tự nhiên (Underspecified): Không nhét con số % thương tật hay mã số nghị định kỹ thuật vào câu hỏi nếu người dân bình thường không nói vậy; phần `answer` sẽ giải thích rõ điều kiện/ngưỡng theo `raw_text`.
5. CẤM TUYỆT ĐỐI các từ tự quy chiếu ("tội này", "hành vi này", "quy định này", "điều này", "luật này") và CẤM lộ số "Điều X" trong câu hỏi.
6. Độ dài câu hỏi: ngắn gọn **6–18 từ**.

Quy tắc `answer` (IRAC 3 phần xuống dòng bằng `\n` + trích dẫn nguyên văn `"..."` từ `raw_text`):
- Nếu `question_type = "yes_no"`, `short_answer` chỉ được là `"Có"` hoặc `"Không"`.
- Bắt buộc đủ 3 dòng Markdown:
  **Kết luận:** (hoặc **Kết luận trực tiếp:**) ...
  **Căn cứ pháp lý:** [article_number], [law_name].
  **Giải thích áp dụng:** (hoặc **Giải thích chi tiết:**) ...
- Mọi con số tiền phạt / năm tù phải khớp chính xác 100% với `raw_text`."""


MULTIHOP_SYSTEM_PROMPT = """Bạn là chuyên gia xây dựng dữ liệu Multi-Hop Legal QA (Hỏi đáp Pháp lý Đa điều luật) tiếng Việt theo chuẩn LegalBench-RAG (arXiv:2408.10343) và ALQAC, sử dụng văn phong hỏi đời thường của người dân Việt Nam.

Nhiệm vụ: Với MỖI cặp gồm **2 đoạn điều luật có liên kết thực tế** (`Đoạn 1` và `Đoạn 2`), hãy sinh **2 cặp câu hỏi – trả lời (Q&A) Đa điều luật** (1 câu tình huống kết hợp và 1 câu hỏi chế tài/hệ quả hoặc đúng/sai kết hợp):

QUY TẮC CÂU HỎI MULTI-HOP ĐỜI THƯỜNG:
1. Câu hỏi PHẢI đặt ra một tình huống thực tế tự nhiên khiến người trả lời **cần kết hợp thông tin từ CẢ Đoạn 1 VÀ Đoạn 2** mới giải đáp trọn vẹn (ví dụ: vừa hỏi quy tắc/điều kiện/hành vi ở Đoạn 1, vừa hỏi mức phạt tiền/trừ điểm/đi tù hoặc thủ tục hệ quả ở Đoạn 2).
2. Dùng ngôn ngữ đời thường tự nhiên của người Việt (ngôi xưng "tôi", "tui", "bạn tôi", "ông kia", "công ty tôi" hoặc lược chủ ngữ; từ vựng dân dã, tránh chép nguyên văn câu chữ luật; độ dài **10–24 từ**).
3. CẤM dùng từ tự quy chiếu ("tội này", "quy định này", "luật này", "điều này") và CẤM lộ sẵn số "Điều X" trong câu hỏi.

QUY TẮC CÂU TRẢ LỜI MULTI-HOP (IRAC 3 PHẦN + TRÍCH DẪN ĐỦ 2 ĐIỀU):
- Trung thực tuyệt đối (Zero Hallucination): CHỈ dùng thông tin từ Đoạn 1 và Đoạn 2. Mọi con số phạt tiền, năm tù phải khớp chính xác 100% với văn bản gốc.
- Bắt buộc xuống dòng bằng `\n` giữa 3 phần Markdown (ưu tiên trích dẫn ngắn `"..."` nguyên văn):
  **Kết luận:** (hoặc **Kết luận trực tiếp:**) [Tổng hợp câu trả lời trực tiếp cho cả 2 khía cạnh của câu hỏi; nếu `question_type="yes_no"` thì `short_answer` chỉ là `"Có"` hoặc `"Không"`].
  **Căn cứ pháp lý:** [BẮT BUỘC ghi rõ đầy đủ Điều/Khoản và Tên văn bản có dấu của CẢ Đoạn 1 VÀ Đoạn 2].
  **Giải thích chi tiết:** [Phân tích rõ vế 1 theo Đoạn 1 và vế 2/chế tài theo Đoạn 2 một cách mạch lạc]."""


FIX_SELF_REF_SYSTEM_PROMPT = """Bạn là chuyên gia làm sạch câu hỏi pháp lý tiếng Việt.
Các câu hỏi dưới đây đang bị lỗi dùng từ TỰ QUY CHIẾU MƠ HỒ ("tội này", "quy định này", "hành vi này", "trường hợp này"...) khiến câu hỏi đứng độc lập bị mất ngữ cảnh.
Hãy viết lại câu hỏi ngắn gọn (7–18 từ), tự nhiên như người dân hỏi, thay cụm tự quy chiếu bằng đúng tên hành vi/tình huống cụ thể trong `raw_text`, GIỮ NGUYÊN 100% đáp án `short_answer` và `answer` hiện có, KHÔNG lộ số "Điều X", KHÔNG còn bất kỳ cụm "...này" tự quy chiếu nào."""


class TriageItemResult(BaseModel):
    item_id: str = Field(description="Giữ nguyên chính xác item_id đầu vào.")
    cleaned_question: str = Field(
        description="Câu hỏi chỉ sửa lỗi chính tả/nhầm dấu rõ ràng, giữ nguyên 100% khẩu ngữ đời thường."
    )
    spell_fixes: list[str] = Field(
        default_factory=list,
        description="Danh sách các cụm sửa lỗi chính tả dạng 'cũ -> mới'; để rỗng nếu không sửa.",
    )
    alignment: Literal["on_topic", "partial_topic", "off_topic"] = Field(
        description="Đánh giá mức độ khớp giữa câu hỏi và nội dung điều luật được giao."
    )
    alignment_reason: str = Field(description="Giải thích ngắn gọn lý do đánh giá alignment.")
    question_type: Literal["yes_no", "fine_inquiry", "prison_inquiry", "statute_lookup"] = Field(
        description="Loại câu hỏi phù hợp nhất."
    )
    short_answer: str = Field(
        description="'Có' hoặc 'Không' nếu yes_no; đáp án ngắn cốt lõi nếu free_text; chuỗi rỗng nếu off_topic."
    )
    answer: str = Field(
        description="Câu trả lời 3 phần IRAC xuống dòng nếu on_topic/partial_topic; chuỗi rỗng nếu off_topic."
    )


class TriageBatchResponse(BaseModel):
    items: list[TriageItemResult]


class ExpandedQAItem(BaseModel):
    chunk_id: str = Field(description="Giữ nguyên chính xác chunk_id đầu vào.")
    question_type: Literal["yes_no", "fine_inquiry", "prison_inquiry", "statute_lookup"]
    query_style: Literal["short_colloquial", "casual_scenario"]
    question: str = Field(description="Câu hỏi đời thường ngắn 6-18 từ, từ vựng khác biệt với raw_text.")
    short_answer: str
    answer: str


class ExpandedBatchResponse(BaseModel):
    items: list[ExpandedQAItem]


class MultiHopGeneratedQA(BaseModel):
    question_type: Literal["yes_no", "fine_inquiry", "prison_inquiry", "statute_lookup"]
    query_style: Literal["short_colloquial", "casual_scenario"]
    question: str = Field(description="Câu hỏi đời thường 10-24 từ chạm tới cả 2 đoạn điều luật.")
    short_answer: str
    answer: str = Field(description="Câu trả lời 3 phần IRAC trích dẫn rõ cả 2 Điều luật.")


class MultiHopPairResult(BaseModel):
    pair_id: str = Field(description="Giữ nguyên chính xác pair_id đầu vào.")
    qa_items: list[MultiHopGeneratedQA] = Field(description="Danh sách 2 cặp Q&A đa điều luật.")


class MultiHopBatchResponse(BaseModel):
    pairs: list[MultiHopPairResult]


class FixedSelfRefItem(BaseModel):
    qa_id: str
    rewritten_question: str


class FixedSelfRefBatchResponse(BaseModel):
    items: list[FixedSelfRefItem]


# ---------------------------------------------------------------------------
# Tiện ích cơ bản, Chuẩn hóa & Kiểm định chất lượng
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
    return logging.getLogger("upgrade_dataset")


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
    """Xóa ký tự điều khiển vô hình (`\u200b`...) và chuẩn hóa khoảng trắng cơ bản."""
    cleaned = CONTROL_CHARS_RE.sub("", text or "")
    cleaned = " ".join(cleaned.split())
    # Xóa khoảng trắng thừa ngay trước dấu chấm hỏi/chấm than nếu có ("không ?" -> "không?")
    cleaned = re.sub(r"\s+([?!.,;:])", r"\1", cleaned)
    return cleaned.strip()


def fix_vietnamese_law_names(text: str) -> str:
    if not text:
        return text
    out = text
    for bad, good in UNACCENTED_REPLACEMENTS:
        out = out.replace(bad, good)
    out = out.replace("Nghị định 168/2024/NĐ-CP (168/2024/NĐ-CP)", "Nghị định 168/2024/NĐ-CP")
    return out


def normalize_three_part_answer(answer: str) -> str:
    ans = fix_vietnamese_law_names(CONTROL_CHARS_RE.sub("", (answer or "").strip()))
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
    low = (short_ans or "").strip().lower().rstrip(".!,;")
    if low in ("có", "co", "đúng", "dung"):
        return "Có"
    if low in ("không", "khong", "sai"):
        return "Không"
    m = re.search(r"\*\*Kết luận[^*]*:\*\*\s*(Có|Không)\b", full_ans, re.IGNORECASE)
    if m:
        return "Có" if m.group(1).lower() == "có" else "Không"
    return None


def is_numeric_grounded(short_answer: str, combined_raw_text: str) -> bool:
    nums = re.findall(r"\d+(?:\.\d+)*", short_answer or "")
    if not nums:
        return True
    raw_nums = {n.lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)*", combined_raw_text or "")}
    return all((n.lstrip("0") or "0") in raw_nums for n in nums)


def compute_lexical_overlap(question: str, combined_raw_text: str) -> float:
    """Tính tỷ lệ từ khóa (>=2 ký tự) trong `question` xuất hiện trực tiếp trong `raw_text`."""
    q_toks = set(WORD_RE.findall((question or "").lower()))
    if not q_toks:
        return 0.0
    d_toks = set(WORD_RE.findall((combined_raw_text or "").lower()))
    return round(len(q_toks & d_toks) / len(q_toks), 4)


def validate_qa_candidate(
    *,
    question: str,
    short_answer: str,
    answer: str,
    question_type: str,
    evidence_chunks: list[dict],
    allow_article_in_q: bool = False,
    require_all_articles_cited: bool = True,
) -> tuple[bool, str, str, str]:
    """
    Kiểm định nghiêm ngặt 1 cặp Q&A (cả đơn điều luật lẫn đa điều luật).
    Trả về `(is_valid, reject_reason, norm_short_answer, norm_answer)`.
    """
    q = clean_surface_text(fix_vietnamese_law_names(question))
    s_ans = clean_surface_text(fix_vietnamese_law_names(short_answer))
    f_ans = normalize_three_part_answer(answer)

    if len(q) < 8 or len(q.split()) < 4 or not f_ans:
        return False, "empty_or_too_short", s_ans, f_ans

    if VAGUE_SELF_REF_RE.search(q):
        return False, "vague_self_reference", s_ans, f_ans

    if not allow_article_in_q and question_type in ("yes_no", "statute_lookup") and LEAK_ARTICLE_IN_Q_RE.search(q):
        return False, "leaked_article_in_question", s_ans, f_ans

    if PROMPT_LEAK_RE.search(q) or PROMPT_LEAK_RE.search(f_ans):
        return False, "prompt_keyword_leak", s_ans, f_ans

    if "**Căn cứ pháp lý:**" not in f_ans or "**Giải thích" not in f_ans or len(f_ans.splitlines()) < 3:
        return False, "missing_3_part_structure", s_ans, f_ans

    combined_raw = "\n".join(c.get("raw_text") or "" for c in evidence_chunks)
    has_fine = any(bool(c.get("fine_range")) for c in evidence_chunks)
    has_prison = any(bool(c.get("prison_range")) for c in evidence_chunks)

    if question_type == "fine_inquiry":
        if not has_fine:
            return False, "fine_without_range", s_ans, f_ans
        if not is_numeric_grounded(s_ans, combined_raw):
            return False, "ungrounded_fine_number", s_ans, f_ans

    if question_type == "prison_inquiry":
        if not has_prison:
            return False, "prison_without_range", s_ans, f_ans
        if not is_numeric_grounded(s_ans, combined_raw):
            return False, "ungrounded_prison_number", s_ans, f_ans

    if question_type == "yes_no":
        yn = normalize_yes_no_short(s_ans, f_ans)
        if not yn:
            return False, "invalid_yes_no", s_ans, f_ans
        s_ans = yn

    # Kiểm tra trích dẫn số Điều trong answer
    dieu_list = [str(c.get("dieu_so") or "").strip() for c in evidence_chunks if str(c.get("dieu_so") or "").strip()]
    low_ans = f_ans.lower()
    if require_all_articles_cited:
        for ds in dieu_list:
            if f"điều {ds}".lower() not in low_ans:
                return False, f"missing_article_citation_dieu_{ds}", s_ans, f_ans
    elif dieu_list and not any(f"điều {ds}".lower() in low_ans for ds in dieu_list):
        return False, "missing_any_article_citation", s_ans, f_ans

    return True, "ok", s_ans, f_ans


# ---------------------------------------------------------------------------
# Helper gọi Gemini Structured Outputs (Thread-safe + Model Cooldown)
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
                    logger.warning(
                        "[%s] Het quota (429) -> tam nghi %ds, chuyen model du phong...",
                        current_model,
                        QUOTA_COOLDOWN_SECONDS,
                    )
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
# Nạp dữ liệu câu hỏi con người từ Google Forms & các file CSV cộng tác viên
# ---------------------------------------------------------------------------
def load_topic_catalog(human_dir: Path) -> dict[str, dict]:
    catalog: dict[str, dict] = {}
    csv_candidates = list(sorted((human_dir / "packs").glob("pack_*.csv")))
    master_csv = human_dir / "my_real_queries_template.csv"
    if master_csv.exists():
        csv_candidates.append(master_csv)

    for cf in csv_candidates:
        for row in csv.DictReader(cf.open("r", encoding="utf-8-sig")):
            tid = (row.get("topic_id") or "").strip()
            if tid and tid not in catalog:
                catalog[tid] = {
                    "topic_id": tid,
                    "split_origin": (row.get("split_origin") or "").strip(),
                    "hop_type": (row.get("hop_type") or "single_hop").strip(),
                    "linh_vuc": (row.get("linh_vuc") or "").strip(),
                    "chunk_ids": [c.strip() for c in (row.get("chunk_ids") or "").split(";") if c.strip()],
                }
    return catalog


def load_raw_human_submissions(human_dir: Path, topic_catalog: dict[str, dict]) -> list[dict]:
    """Đọc toàn bộ câu hỏi con người từ `google_forms_responses.csv` và các file `packs/*.csv` đã điền."""
    submissions: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_submission(tid: str, raw_q: str, annotator: str, source_name: str) -> None:
        q_clean_ctrl = clean_surface_text(raw_q)
        if not tid or tid not in topic_catalog or len(q_clean_ctrl) < 4:
            return
        dedup_key = (tid, re.sub(r"\W+", " ", q_clean_ctrl.lower()).strip())
        if dedup_key in seen_pairs:
            return
        seen_pairs.add(dedup_key)
        meta = topic_catalog[tid]
        item_idx = len(submissions) + 1
        submissions.append(
            {
                "item_id": f"HQ_{item_idx:03d}__{tid}",
                "topic_id": tid,
                "split_origin": meta["split_origin"],
                "hop_type": meta["hop_type"],
                "linh_vuc": meta["linh_vuc"],
                "chunk_ids": meta["chunk_ids"],
                "question_raw": q_clean_ctrl,
                "annotator_id": (annotator or "anonymous").strip() or "anonymous",
                "source": source_name,
            }
        )

    gform_csv = human_dir / "google_forms_responses.csv"
    if gform_csv.exists():
        for row in csv.DictReader(gform_csv.open("r", encoding="utf-8-sig")):
            _add_submission(
                (row.get("topic_id") or "").strip(),
                row.get("your_question_1") or "",
                row.get("annotator_id") or "",
                "google_forms_responses.csv",
            )

    for cf in sorted((human_dir / "packs").glob("*.csv")):
        for row in csv.DictReader(cf.open("r", encoding="utf-8-sig")):
            tid = (row.get("topic_id") or "").strip()
            ann = row.get("annotator_id") or cf.stem
            if (row.get("your_question_1") or "").strip():
                _add_submission(tid, row["your_question_1"], ann, cf.name)
            if (row.get("your_question_2_optional") or "").strip():
                _add_submission(tid, row["your_question_2_optional"], ann, cf.name)

    return submissions


# ---------------------------------------------------------------------------
# PHA 2A: Human Query Triage & Dual-View Normalization
# ---------------------------------------------------------------------------
def _format_triage_block(sub: dict, kb_by_id: dict[str, dict]) -> str:
    chunk_texts = []
    for i, cid in enumerate(sub["chunk_ids"], start=1):
        kb = kb_by_id[cid]
        law_vi = canonical_law_name(kb["so_hieu"], kb.get("law_name", ""))
        chunk_texts.append(
            f"  [Đoạn {i} | chunk_id={cid} | {kb['article_number']} — {law_vi}]\n"
            f"  fine_range={kb.get('fine_range')} | prison_range={kb.get('prison_range')}\n"
            f"  raw_text:\n  \"\"\"\n  {kb.get('raw_text', '')}\n  \"\"\""
        )
    return (
        f"=== ITEM_ID: {sub['item_id']} (hop_type={sub['hop_type']}) ===\n"
        f"- Câu hỏi gốc người dân gõ (`raw_question`): {sub['question_raw']}\n"
        + "\n".join(chunk_texts)
    )


def run_phase_2a_triage(
    submissions: list[dict],
    kb_by_id: dict[str, dict],
    *,
    client,
    model_name: str,
    batch_size: int,
    workers: int,
    retries: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    logger: logging.Logger,
) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "triage_results.jsonl"
    cached_by_id = {r["item_id"]: r for r in load_jsonl(cache_path) if "item_id" in r}

    pending = [s for s in submissions if s["item_id"] not in cached_by_id]
    if pending:
        if client is None:
            raise RuntimeError("Can Gemini API client de chay Pha 2A cho cac cau hoi chua co cache.")
        bs = max(1, batch_size)
        batches = [pending[i : i + bs] for i in range(0, len(pending), bs)]
        write_lock = threading.Lock()
        logger.info(
            "[Pha 2A] Dang kiem dinh %d cau hoi con nguoi (%d batches, batch_size=%d, workers=%d)...",
            len(pending),
            len(batches),
            bs,
            workers,
        )

        def _worker(b_idx: int, batch: list[dict]) -> int:
            prompt = (
                f"Hãy thẩm định, chuẩn hóa chính tả nhẹ (giữ nguyên khẩu ngữ) và sinh đáp án cho {len(batch)} mục dưới đây:\n\n"
                + "\n\n".join(_format_triage_block(s, kb_by_id) for s in batch)
            )
            try:
                parsed, used_m = call_gemini_structured(
                    client,
                    model_name,
                    TRIAGE_SYSTEM_PROMPT,
                    prompt,
                    TriageBatchResponse,
                    label=f"triage_batch_{b_idx}",
                    temperature=0.15,
                    cooldown_until=cooldown_until,
                    cooldown_lock=cooldown_lock,
                    max_retries=retries,
                    logger=logger,
                )
            except Exception as exc:
                if any(tok in str(exc).lower() for tok in ("api_key_invalid", "401", "permission_denied")):
                    raise
                logger.error("[Triage %d/%d] [ERR] Bo qua batch do loi API (chay lai de tu bu): %s", b_idx, len(batches), str(exc).splitlines()[0][:120])
                return 0
            mapped = {it.item_id.strip(): it for it in parsed.items if it.item_id.strip()}
            saved = 0
            with write_lock, cache_path.open("a", encoding="utf-8", newline="\n") as out_f:
                for s in batch:
                    iid = s["item_id"]
                    res = mapped.get(iid)
                    if res is None:
                        continue
                    rec = {
                        **s,
                        "cleaned_question": clean_surface_text(res.cleaned_question) or s["question_raw"],
                        "spell_fixes": res.spell_fixes,
                        "alignment": res.alignment,
                        "alignment_reason": res.alignment_reason.strip(),
                        "question_type": res.question_type,
                        "short_answer": res.short_answer.strip(),
                        "answer": res.answer.strip(),
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cached_by_id[iid] = rec
                    saved += 1
            logger.info("[Triage %d/%d] [OK] %d/%d cau (%s)", b_idx, len(batches), saved, len(batch), used_m)
            return saved

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_worker, idx, b) for idx, b in enumerate(batches, start=1)]
            for fut in as_completed(futs):
                fut.result()

    # Phân loại thành: (1) QA hợp lệ (train / test_real_queries / test_multihop) và (2) style_exemplars_only
    valid_human_qa: list[dict] = []
    style_exemplars_only: list[dict] = []
    triage_details: list[dict] = []
    align_counter: Counter = Counter()
    spell_fix_count = 0

    for s in submissions:
        res = cached_by_id.get(s["item_id"])
        if not res:
            continue

        ev_chunks = [kb_by_id[cid] for cid in res["chunk_ids"] if cid in kb_by_id]
        combined_raw = "\n".join(c.get("raw_text") or "" for c in ev_chunks)
        q_clean = clean_surface_text(fix_vietnamese_law_names(res["cleaned_question"]))
        overlap = compute_lexical_overlap(q_clean, combined_raw)
        if res.get("spell_fixes"):
            spell_fix_count += 1

        alignment = res["alignment"]
        final_status = alignment
        reject_note = ""

        if alignment in ("on_topic", "partial_topic"):
            # Cho phép câu người thật hỏi "thuộc điều nào khoản nào?" (allow_article_in_q=True vì không lộ số Điều cụ thể)
            # Với partial_topic trên multi_hop (người dùng chỉ hỏi 1 vế), chỉ yêu cầu trích dẫn ít nhất 1 Điều liên quan
            req_all = (alignment == "on_topic") and (res["hop_type"] == "multi_hop")
            ok, reason, norm_short, norm_ans = validate_qa_candidate(
                question=q_clean,
                short_answer=res["short_answer"],
                answer=res["answer"],
                question_type=res["question_type"],
                evidence_chunks=ev_chunks,
                allow_article_in_q=not bool(LEAK_ARTICLE_IN_Q_RE.search(q_clean)),
                require_all_articles_cited=req_all,
            )
            if ok:
                primary_kb = ev_chunks[0]
                law_vi = canonical_law_name(primary_kb["so_hieu"], primary_kb.get("law_name", ""))
                if len(ev_chunks) > 1:
                    art_display = " + ".join(
                        f"{c['article_number']} ({canonical_law_name(c['so_hieu'], c.get('law_name', ''))})"
                        for c in ev_chunks
                    )
                else:
                    art_display = primary_kb["article_number"]

                valid_human_qa.append(
                    {
                        "qa_id": f"human__{res['item_id'].lower()}",
                        "chunk_id": primary_kb["chunk_id"],
                        "evidence_chunk_ids": res["chunk_ids"],
                        "hop_type": res["hop_type"],
                        "query_origin": "human_authored",
                        "split_origin": res["split_origin"],
                        "alignment": alignment,
                        "annotator_id": res["annotator_id"],
                        "law_name": law_vi,
                        "so_hieu": primary_kb["so_hieu"],
                        "linh_vuc": res["linh_vuc"],
                        "article_number": art_display,
                        "dieu_so": str(primary_kb.get("dieu_so") or ""),
                        "khoan_so": primary_kb.get("khoan_so"),
                        "question_type": res["question_type"],
                        "answer_type": "yes_no" if res["question_type"] == "yes_no" else "free_text",
                        "query_style": "short_colloquial" if len(q_clean.split()) <= 12 else "casual_scenario",
                        "question": q_clean,
                        "question_raw": res["question_raw"],
                        "lexical_overlap": overlap,
                        "short_answer": norm_short,
                        "answer": norm_ans,
                    }
                )
            else:
                final_status = "demoted_to_style_only"
                reject_note = reason
                style_exemplars_only.append(
                    {
                        "item_id": res["item_id"],
                        "split_origin": res["split_origin"],
                        "hop_type": res["hop_type"],
                        "linh_vuc": res["linh_vuc"],
                        "question": q_clean,
                        "question_raw": res["question_raw"],
                        "reason": f"{alignment} -> QA check failed ({reason})",
                    }
                )
        else:
            # Trường hợp 3: Trật chủ đề -> giữ lại để học văn phong tự nhiên của người hỏi!
            if len(q_clean.split()) >= 4 and not VAGUE_SELF_REF_RE.search(q_clean):
                style_exemplars_only.append(
                    {
                        "item_id": res["item_id"],
                        "split_origin": res["split_origin"],
                        "hop_type": res["hop_type"],
                        "linh_vuc": res["linh_vuc"],
                        "question": q_clean,
                        "question_raw": res["question_raw"],
                        "reason": res["alignment_reason"],
                    }
                )

        align_counter[final_status] += 1
        triage_details.append(
            {
                "item_id": res["item_id"],
                "topic_id": res["topic_id"],
                "annotator_id": res["annotator_id"],
                "split_origin": res["split_origin"],
                "hop_type": res["hop_type"],
                "question_raw": res["question_raw"],
                "cleaned_question": q_clean,
                "spell_fixes": res.get("spell_fixes") or [],
                "alignment": alignment,
                "final_status": final_status,
                "alignment_reason": res["alignment_reason"],
                "qa_validation_note": reject_note or "pass",
                "lexical_overlap": overlap,
            }
        )

    overlaps_valid = [r["lexical_overlap"] for r in valid_human_qa]
    report = {
        "total_human_submissions": len(submissions),
        "annotators_count": len({s["annotator_id"] for s in submissions}),
        "spell_fixed_questions_count": spell_fix_count,
        "status_breakdown": dict(align_counter),
        "valid_human_qa_count": len(valid_human_qa),
        "valid_test_benchmark_count": sum(1 for r in valid_human_qa if r["split_origin"] == "test_benchmark"),
        "valid_train_seed_count": sum(1 for r in valid_human_qa if r["split_origin"] == "train_seed"),
        "style_exemplars_only_count": len(style_exemplars_only),
        "mean_lexical_overlap_valid_pct": round(100.0 * sum(overlaps_valid) / max(1, len(overlaps_valid)), 2),
        "style_exemplars_only": style_exemplars_only,
        "items": triage_details,
    }

    report_path = HUMAN_DIR / "human_queries_triage_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_jsonl(valid_human_qa, CACHE_DIR / "valid_human_qa.jsonl")
    write_jsonl(style_exemplars_only, CACHE_DIR / "style_exemplars_only.jsonl")

    logger.info(
        "=== KET QUA PHA 2A (HUMAN QUERY TRIAGE) ===\n"
        "  - Tong cau hoi con nguoi : %d (tu %d cong tac vien)\n"
        "  - Da sua chinh ta nhe    : %d cau (giu nguyen khau ngu & question_raw)\n"
        "  - Phan loai              : %s\n"
        "  - Hop le dua vao QA      : %d cau (test_benchmark=%d | train_seed=%d | mean_overlap=%.1f%%)\n"
        "  - Giu hoc van phong rieng: %d cau (off_topic / partial_demoted)\n"
        "  - Bao cao chi tiet       : %s",
        report["total_human_submissions"],
        report["annotators_count"],
        spell_fix_count,
        dict(align_counter),
        len(valid_human_qa),
        report["valid_test_benchmark_count"],
        report["valid_train_seed_count"],
        report["mean_lexical_overlap_valid_pct"],
        len(style_exemplars_only),
        report_path,
    )
    return report


def collect_safe_style_exemplars() -> tuple[list[str], list[str]]:
    """
    Chỉ thu thập mẫu câu hỏi văn phong con người từ:
    - `valid_human_qa` có `split_origin == "train_seed"`
    - `style_exemplars_only` (câu `off_topic` hoặc chỉ lấy từ `train_seed` để đảm bảo 0% leakage từ test!)
    Trả về `(single_hop_examples, multi_hop_examples)`.
    """
    valid_qa = load_jsonl(CACHE_DIR / "valid_human_qa.jsonl")
    style_only = load_jsonl(CACHE_DIR / "style_exemplars_only.jsonl")

    sh_ex: list[str] = []
    mh_ex: list[str] = []

    for r in valid_qa:
        if r.get("split_origin") != "train_seed":
            continue
        if r.get("hop_type") == "multi_hop":
            mh_ex.append(r["question"])
        else:
            sh_ex.append(r["question"])

    for r in style_only:
        # Với câu trật chủ đề hoàn toàn (off_topic) hoặc thuộc train_seed, an toàn 100% để học cấu trúc câu
        if r.get("split_origin") == "train_seed" or "off_topic" in str(r.get("reason", "")):
            if r.get("hop_type") == "multi_hop":
                mh_ex.append(r["question"])
            else:
                sh_ex.append(r["question"])

    return sh_ex, mh_ex


# ---------------------------------------------------------------------------
# PHA 2B: Few-Shot Low-Lexical-Overlap Expansion (< 55%)
# ---------------------------------------------------------------------------
def select_chunks_for_low_overlap_expansion(
    kb_rows: list[dict],
    train_articles: set[tuple[str, str]],
    test_articles: set[tuple[str, str]],
    *,
    target_count: int = 240,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed + 101)
    by_domain_train: dict[str, list[dict]] = defaultdict(list)
    by_domain_test: dict[str, list[dict]] = defaultdict(list)

    for r in kb_rows:
        summary = str(r.get("action_summary") or "")
        raw = str(r.get("raw_text") or "")
        if len(summary) < 35 or len(raw) < 120 or BOILERPLATE_SUMMARY_RE.search(summary[:80]):
            continue
        art = (str(r["so_hieu"]), str(r["dieu_so"]))
        dom = str(r.get("linh_vuc") or "")
        if art in train_articles:
            by_domain_train[dom].append(r)
        elif art in test_articles:
            by_domain_test[dom].append(r)

    n_test_total = max(24, round(target_count * 0.12))
    n_train_total = max(0, target_count - n_test_total)
    domains = sorted(by_domain_train.keys())

    selected: list[dict] = []
    for pool_map, quota_total in ((by_domain_train, n_train_total), (by_domain_test, n_test_total)):
        per_dom = max(1, quota_total // max(1, len(domains)))
        for dom in domains:
            pool = list(pool_map.get(dom, []))
            rng.shuffle(pool)
            # Ưu tiên chunk có chế tài phạt tiền / án tù trước
            pool.sort(
                key=lambda x: 1 if (x.get("has_penalty") or x.get("fine_range") or x.get("prison_range")) else 0,
                reverse=True,
            )
            selected.extend(pool[:per_dom])

    return selected[:target_count]


def run_phase_2b_low_overlap_expansion(
    kb_rows: list[dict],
    kb_by_id: dict[str, dict],
    train_articles: set[tuple[str, str]],
    test_articles: set[tuple[str, str]],
    *,
    client,
    model_name: str,
    target_count: int,
    max_overlap: float,
    batch_size: int,
    workers: int,
    retries: int,
    seed: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    logger: logging.Logger,
) -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_cache = CACHE_DIR / "low_overlap_raw.jsonl"
    done_cids = {r["chunk_id"] for r in load_jsonl(raw_cache) if "chunk_id" in r}

    sh_exemplars, _ = collect_safe_style_exemplars()
    exemplar_lines = "\n".join(f"  - \"{q}\"" for q in sh_exemplars[:18])

    targets = select_chunks_for_low_overlap_expansion(
        kb_rows,
        train_articles,
        test_articles,
        target_count=target_count,
        seed=seed,
    )
    pending = [r for r in targets if r["chunk_id"] not in done_cids]

    if pending:
        if client is None:
            raise RuntimeError("Can Gemini API client de chay Pha 2B.")
        bs = max(1, batch_size)
        batches = [pending[i : i + bs] for i in range(0, len(pending), bs)]
        write_lock = threading.Lock()
        logger.info(
            "[Pha 2B] Sinh mo rong Low-Overlap cho %d chunks (%d batches, max_overlap=%.2f)...",
            len(pending),
            len(batches),
            max_overlap,
        )

        def _worker(b_idx: int, batch: list[dict]) -> int:
            blocks = []
            for r in batch:
                law_vi = canonical_law_name(r["so_hieu"], r.get("law_name", ""))
                blocks.append(
                    f"=== CHUNK_ID: {r['chunk_id']} ===\n"
                    f"- Văn bản: {r['article_number']}, {law_vi}\n"
                    f"- Khung phạt tiền: {r.get('fine_range')} | Khung phạt tù: {r.get('prison_range')}\n"
                    f"- Nội dung gốc (`raw_text`):\n\"\"\"\n{r.get('raw_text', '')}\n\"\"\""
                )
            prompt = (
                "Dưới đây là các câu hỏi mẫu thực tế do người dân Việt Nam tự gõ — HÃY HỌC ĐÚNG GIỌNG ĐIỆU KHẨU NGỮ NÀY:\n"
                f"{exemplar_lines}\n\n"
                f"Hãy đặt 1 cặp Q&A đời thường (từ vựng khác hẳn `raw_text`, overlap < 50%) cho mỗi bản ghi trong {len(batch)} đoạn luật sau:\n\n"
                + "\n\n".join(blocks)
            )
            try:
                parsed, used_m = call_gemini_structured(
                    client,
                    model_name,
                    LOW_OVERLAP_SYSTEM_PROMPT,
                    prompt,
                    ExpandedBatchResponse,
                    label=f"expand_batch_{b_idx}",
                    temperature=0.35,
                    cooldown_until=cooldown_until,
                    cooldown_lock=cooldown_lock,
                    max_retries=retries,
                    logger=logger,
                )
            except Exception as exc:
                if any(tok in str(exc).lower() for tok in ("api_key_invalid", "401", "permission_denied")):
                    raise
                logger.error("[Expand %d/%d] [ERR] Bo qua batch do loi API (chay lai de tu bu): %s", b_idx, len(batches), str(exc).splitlines()[0][:120])
                return 0
            saved = 0
            with write_lock, raw_cache.open("a", encoding="utf-8", newline="\n") as out_f:
                for it in parsed.items:
                    cid = it.chunk_id.strip()
                    if cid in kb_by_id:
                        out_f.write(json.dumps(it.model_dump(), ensure_ascii=False) + "\n")
                        saved += 1
            logger.info("[Expand %d/%d] [OK] +%d mau thô (%s)", b_idx, len(batches), saved, used_m)
            return saved

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_worker, idx, b) for idx, b in enumerate(batches, start=1)]
            for fut in as_completed(futs):
                fut.result()

    # Lọc hậu kiểm cứng: lexical_overlap < max_overlap + 100% IRAC & Numeric Grounding
    accepted: list[dict] = []
    reject_cnt: Counter = Counter()
    seen_cids: set[str] = set()

    for raw_item in load_jsonl(raw_cache):
        cid = raw_item.get("chunk_id")
        kb = kb_by_id.get(cid)
        if not kb or cid in seen_cids:
            continue
        q_clean = clean_surface_text(fix_vietnamese_law_names(raw_item.get("question") or ""))
        ov = compute_lexical_overlap(q_clean, kb.get("raw_text") or "")
        if ov >= max_overlap:
            reject_cnt["overlap_too_high"] += 1
            continue

        ok, reason, norm_s, norm_a = validate_qa_candidate(
            question=q_clean,
            short_answer=raw_item.get("short_answer") or "",
            answer=raw_item.get("answer") or "",
            question_type=raw_item.get("question_type") or "statute_lookup",
            evidence_chunks=[kb],
            allow_article_in_q=False,
            require_all_articles_cited=True,
        )
        if not ok:
            reject_cnt[reason] += 1
            continue

        seen_cids.add(cid)
        art_key = (str(kb["so_hieu"]), str(kb["dieu_so"]))
        split_target = "test" if art_key in test_articles else "train"
        law_vi = canonical_law_name(kb["so_hieu"], kb.get("law_name", ""))
        accepted.append(
            {
                "qa_id": f"{cid}__lowov_{raw_item['question_type']}",
                "chunk_id": cid,
                "evidence_chunk_ids": [cid],
                "hop_type": "single_hop",
                "query_origin": "human_style_expanded",
                "split_target": split_target,
                "law_name": law_vi,
                "so_hieu": kb["so_hieu"],
                "linh_vuc": kb["linh_vuc"],
                "article_number": kb["article_number"],
                "dieu_so": str(kb.get("dieu_so") or ""),
                "khoan_so": kb.get("khoan_so"),
                "question_type": raw_item["question_type"],
                "answer_type": "yes_no" if raw_item["question_type"] == "yes_no" else "free_text",
                "query_style": raw_item.get("query_style") or "casual_scenario",
                "question": q_clean,
                "lexical_overlap": ov,
                "short_answer": norm_s,
                "answer": norm_a,
            }
        )

    mean_ov = 100.0 * sum(r["lexical_overlap"] for r in accepted) / max(1, len(accepted))
    logger.info(
        "[Pha 2B] Hoan tat loc Low-Overlap (<%.0f%%): giu=%d mau (mean_overlap=%.1f%%) | loai=%s",
        max_overlap * 100,
        len(accepted),
        mean_ov,
        dict(reject_cnt),
    )
    return accepted


# ---------------------------------------------------------------------------
# PHA 2C: Multi-Hop Cross-Article Legal QA
# ---------------------------------------------------------------------------
def mine_multihop_chunk_pairs(
    kb_rows: list[dict],
    kb_embeddings: np.ndarray,
    train_articles: set[tuple[str, str]],
    test_articles: set[tuple[str, str]],
    *,
    total_pairs: int = 180,
) -> list[dict]:
    """
    Đào ~180 cặp điều luật liên kết ngữ nghĩa chặt bằng `BAAI/bge-m3`,
    đảm bảo 0% Data Leakage (cả 2 chunk trong 1 cặp phải cùng thuộc `train` hoặc cùng thuộc `test`).
    """
    def _split_of(rec: dict) -> Optional[str]:
        k = (str(rec.get("so_hieu") or ""), str(rec.get("dieu_so") or ""))
        if k in test_articles:
            return "test"
        if k in train_articles:
            return "train"
        return None

    # 6 nhóm liên kết chéo & nội bộ khác Điều: (law_a, law_b, domain, quota, min_sim, max_sim)
    recipes = [
        ("36/2024/QH15", "168/2024/NĐ-CP", "giao_thong", 45, 0.68, 0.93),
        ("168/2024/NĐ-CP", "100/2015/QH13", "giao_thong", 25, 0.66, 0.92),
        ("91/2015/QH13", "36/2005/QH11", "kinh_te", 35, 0.68, 0.93),
        ("59/2020/QH14", "143/2025/QH15", "kinh_te", 20, 0.65, 0.92),
        ("15/2023/QH15", "114/2025/QH15", "y_te", 25, 0.64, 0.92),
        ("100/2015/QH13", "101/2015/QH13", "hinh_su_dan_su", 30, 0.68, 0.92),
    ]

    idx_by_law: dict[str, list[int]] = defaultdict(list)
    split_by_idx: dict[int, Optional[str]] = {}
    for idx, r in enumerate(kb_rows):
        sp = _split_of(r)
        split_by_idx[idx] = sp
        summary = str(r.get("action_summary") or "")
        if sp and len(summary) >= 35 and not BOILERPLATE_SUMMARY_RE.search(summary[:80]):
            idx_by_law[str(r["so_hieu"])].append(idx)

    pairs: list[dict] = []
    used_art_pairs: set[tuple[str, str, str, str]] = set()
    chunk_use_count: Counter = Counter()

    for r_idx, (law_a, law_b, dom, quota, min_sim, max_sim) in enumerate(recipes, start=1):
        la = idx_by_law.get(law_a, [])
        lb = idx_by_law.get(law_b, [])
        if not la or not lb:
            continue

        sim_mat = kb_embeddings[la] @ kb_embeddings[lb].T
        cands_test: list[tuple[float, int, int]] = []
        cands_train: list[tuple[float, int, int]] = []

        for ia, doc_a in enumerate(la):
            sp_a = split_by_idx[doc_a]
            row_s = sim_mat[ia]
            top_b = np.argsort(row_s)[::-1][:4]
            for ib in top_b:
                sim = float(row_s[ib])
                if not (min_sim <= sim <= max_sim):
                    continue
                doc_b = lb[int(ib)]
                if split_by_idx[doc_b] != sp_a:
                    continue
                if sp_a == "test":
                    cands_test.append((sim, doc_a, doc_b))
                elif sp_a == "train":
                    cands_train.append((sim, doc_a, doc_b))

        cands_test.sort(key=lambda x: x[0], reverse=True)
        cands_train.sort(key=lambda x: x[0], reverse=True)

        test_target = max(2, round(quota * 0.12))
        picked_for_recipe = 0

        for target_sp, cand_list, sub_quota in (
            ("test", cands_test, test_target),
            ("train", cands_train, quota),
        ):
            sub_picked = 0
            for sim, doc_a, doc_b in cand_list:
                if picked_for_recipe >= quota or sub_picked >= sub_quota:
                    break
                ra, rb = kb_rows[doc_a], kb_rows[doc_b]
                # Mỗi chunk chỉ tham gia tối đa 2 cặp để đảm bảo đa dạng điều luật
                if chunk_use_count[ra["chunk_id"]] >= 2 or chunk_use_count[rb["chunk_id"]] >= 2:
                    continue
                art_sig = (ra["so_hieu"], str(ra["dieu_so"]), rb["so_hieu"], str(rb["dieu_so"]))
                if art_sig in used_art_pairs:
                    continue

                used_art_pairs.add(art_sig)
                chunk_use_count[ra["chunk_id"]] += 1
                chunk_use_count[rb["chunk_id"]] += 1
                picked_for_recipe += 1
                sub_picked += 1

                pairs.append(
                    {
                        "pair_id": f"MHP_{len(pairs) + 1:03d}__{dom}",
                        "split_target": target_sp,
                        "linh_vuc": dom,
                        "cosine_sim": round(sim, 4),
                        "chunk_ids": [ra["chunk_id"], rb["chunk_id"]],
                    }
                )

    return pairs[:total_pairs]


def run_phase_2c_multihop(
    kb_rows: list[dict],
    kb_by_id: dict[str, dict],
    kb_embeddings: np.ndarray,
    train_articles: set[tuple[str, str]],
    test_articles: set[tuple[str, str]],
    *,
    client,
    model_name: str,
    total_pairs: int,
    batch_size: int,
    workers: int,
    retries: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    logger: logging.Logger,
) -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_cache = CACHE_DIR / "multihop_raw.jsonl"
    cached_pairs = {r["pair_id"]: r for r in load_jsonl(raw_cache) if "pair_id" in r}

    sh_ex, mh_ex = collect_safe_style_exemplars()
    style_pool = (mh_ex + sh_ex)[:14]
    exemplar_lines = "\n".join(f"  - \"{q}\"" for q in style_pool)

    pairs = mine_multihop_chunk_pairs(
        kb_rows,
        kb_embeddings,
        train_articles,
        test_articles,
        total_pairs=total_pairs,
    )
    pair_by_id = {p["pair_id"]: p for p in pairs}
    pending = [p for p in pairs if p["pair_id"] not in cached_pairs]

    if pending:
        if client is None:
            raise RuntimeError("Can Gemini API client de chay Pha 2C.")
        bs = max(1, batch_size)
        batches = [pending[i : i + bs] for i in range(0, len(pending), bs)]
        write_lock = threading.Lock()
        logger.info(
            "[Pha 2C] Sinh Multi-Hop QA cho %d cap dieu luat (%d batches, batch_size=%d)...",
            len(pending),
            len(batches),
            bs,
        )

        def _worker(b_idx: int, batch: list[dict]) -> int:
            blocks = []
            for p in batch:
                ca, cb = kb_by_id[p["chunk_ids"][0]], kb_by_id[p["chunk_ids"][1]]
                la_vi = canonical_law_name(ca["so_hieu"], ca.get("law_name", ""))
                lb_vi = canonical_law_name(cb["so_hieu"], cb.get("law_name", ""))
                blocks.append(
                    f"=== PAIR_ID: {p['pair_id']} ===\n"
                    f"[Đoạn 1] {ca['article_number']}, {la_vi} | fine={ca.get('fine_range')} | prison={ca.get('prison_range')}\n"
                    f"\"\"\"\n{ca.get('raw_text', '')}\n\"\"\"\n"
                    f"[Đoạn 2] {cb['article_number']}, {lb_vi} | fine={cb.get('fine_range')} | prison={cb.get('prison_range')}\n"
                    f"\"\"\"\n{cb.get('raw_text', '')}\n\"\"\""
                )
            prompt = (
                "Học theo văn phong hỏi tự nhiên, đời thường của người Việt dưới đây:\n"
                f"{exemplar_lines}\n\n"
                f"Hãy sinh đúng 2 cặp Q&A Đa điều luật (trích dẫn đủ cả Đoạn 1 và Đoạn 2) cho mỗi cặp trong {len(batch)} cặp sau:\n\n"
                + "\n\n".join(blocks)
            )
            try:
                parsed, used_m = call_gemini_structured(
                    client,
                    model_name,
                    MULTIHOP_SYSTEM_PROMPT,
                    prompt,
                    MultiHopBatchResponse,
                    label=f"multihop_batch_{b_idx}",
                    temperature=0.3,
                    cooldown_until=cooldown_until,
                    cooldown_lock=cooldown_lock,
                    max_retries=retries,
                    logger=logger,
                )
            except Exception as exc:
                if any(tok in str(exc).lower() for tok in ("api_key_invalid", "401", "permission_denied")):
                    raise
                logger.error("[MultiHop %d/%d] [ERR] Bo qua batch do loi API (chay lai de tu bu): %s", b_idx, len(batches), str(exc).splitlines()[0][:120])
                return 0
            saved = 0
            with write_lock, raw_cache.open("a", encoding="utf-8", newline="\n") as out_f:
                for pr in parsed.pairs:
                    pid = pr.pair_id.strip()
                    if pid in pair_by_id and pr.qa_items:
                        rec = {"pair_id": pid, "qa_items": [it.model_dump() for it in pr.qa_items]}
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cached_pairs[pid] = rec
                        saved += 1
            logger.info("[MultiHop %d/%d] [OK] %d/%d cap (%s)", b_idx, len(batches), saved, len(batch), used_m)
            return saved

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_worker, idx, b) for idx, b in enumerate(batches, start=1)]
            for fut in as_completed(futs):
                fut.result()

    # Hậu kiểm: bắt buộc trích dẫn ĐỦ CẢ 2 ĐIỀU LUẬT + 100% Numeric Grounding
    accepted_mh: list[dict] = []
    reject_cnt: Counter = Counter()

    for p in pairs:
        cached = cached_pairs.get(p["pair_id"])
        if not cached:
            continue
        ev_chunks = [kb_by_id[cid] for cid in p["chunk_ids"]]
        combined_raw = "\n".join(c.get("raw_text") or "" for c in ev_chunks)
        primary_kb, second_kb = ev_chunks[0], ev_chunks[1]
        la_vi = canonical_law_name(primary_kb["so_hieu"], primary_kb.get("law_name", ""))
        lb_vi = canonical_law_name(second_kb["so_hieu"], second_kb.get("law_name", ""))
        art_display = f"{primary_kb['article_number']} ({la_vi}) + {second_kb['article_number']} ({lb_vi})"

        for idx_q, item in enumerate(cached.get("qa_items") or [], start=1):
            q_clean = clean_surface_text(fix_vietnamese_law_names(item.get("question") or ""))
            qtype = item.get("question_type") or "statute_lookup"
            ok, reason, norm_s, norm_a = validate_qa_candidate(
                question=q_clean,
                short_answer=item.get("short_answer") or "",
                answer=item.get("answer") or "",
                question_type=qtype,
                evidence_chunks=ev_chunks,
                allow_article_in_q=False,
                require_all_articles_cited=True,
            )
            if not ok:
                reject_cnt[reason] += 1
                continue

            accepted_mh.append(
                {
                    "qa_id": f"{p['pair_id'].lower()}__mh_{idx_q}_{qtype}",
                    "chunk_id": primary_kb["chunk_id"],
                    "evidence_chunk_ids": p["chunk_ids"],
                    "hop_type": "multi_hop",
                    "query_origin": "human_style_expanded",
                    "split_target": p["split_target"],
                    "law_name": la_vi,
                    "so_hieu": primary_kb["so_hieu"],
                    "linh_vuc": p["linh_vuc"],
                    "article_number": art_display,
                    "dieu_so": str(primary_kb.get("dieu_so") or ""),
                    "khoan_so": primary_kb.get("khoan_so"),
                    "question_type": qtype,
                    "answer_type": "yes_no" if qtype == "yes_no" else "free_text",
                    "query_style": item.get("query_style") or "casual_scenario",
                    "question": q_clean,
                    "lexical_overlap": compute_lexical_overlap(q_clean, combined_raw),
                    "short_answer": norm_s,
                    "answer": norm_a,
                }
            )

    logger.info(
        "[Pha 2C] Hoan tat Multi-Hop QA: giu=%d mau (train=%d | test=%d) | loai=%s",
        len(accepted_mh),
        sum(1 for r in accepted_mh if r["split_target"] == "train"),
        sum(1 for r in accepted_mh if r["split_target"] == "test"),
        dict(reject_cnt),
    )
    return accepted_mh


# ---------------------------------------------------------------------------
# PHA 2D: Dọn 7 câu tự quy chiếu mờ & Hợp nhất toàn bộ Dataset Schema v2.0
# ---------------------------------------------------------------------------
def clean_vague_self_refs_in_base(
    rows: list[dict],
    kb_by_id: dict[str, dict],
    *,
    client,
    model_name: str,
    retries: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    logger: logging.Logger,
) -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fix_cache_path = CACHE_DIR / "fixed_vague_refs.jsonl"
    fixed_map = {r["qa_id"]: r["rewritten_question"] for r in load_jsonl(fix_cache_path) if "qa_id" in r}

    to_fix = [r for r in rows if VAGUE_SELF_REF_RE.search(r.get("question") or "") and r["qa_id"] not in fixed_map]
    if to_fix and client is not None:
        blocks = []
        for r in to_fix:
            kb = kb_by_id[r["chunk_id"]]
            blocks.append(
                f"- qa_id: {r['qa_id']}\n"
                f"  câu hỏi lỗi: {r['question']}\n"
                f"  đáp án ngắn cần giữ đúng: {r['short_answer']}\n"
                f"  raw_text: {kb.get('raw_text', '')[:700]}"
            )
        prompt = "Hãy viết lại các câu hỏi dưới đây để xóa bỏ hoàn toàn từ tự quy chiếu mơ hồ:\n\n" + "\n\n".join(blocks)
        parsed, _ = call_gemini_structured(
            client,
            model_name,
            FIX_SELF_REF_SYSTEM_PROMPT,
            prompt,
            FixedSelfRefBatchResponse,
            label="fix_vague_self_ref",
            temperature=0.2,
            cooldown_until=cooldown_until,
            cooldown_lock=cooldown_lock,
            max_retries=retries,
            logger=logger,
        )
        with fix_cache_path.open("a", encoding="utf-8", newline="\n") as f:
            for it in parsed.items:
                nq = clean_surface_text(fix_vietnamese_law_names(it.rewritten_question))
                if nq and not VAGUE_SELF_REF_RE.search(nq) and not LEAK_ARTICLE_IN_Q_RE.search(nq):
                    fixed_map[it.qa_id.strip()] = nq
                    f.write(json.dumps({"qa_id": it.qa_id.strip(), "rewritten_question": nq}, ensure_ascii=False) + "\n")

    # Kiểm đếm số câu mỗi Điều để đảm bảo nếu phải bỏ 1 câu chưa sửa được thì Điều đó vẫn còn câu khác
    article_counts = Counter((str(r["so_hieu"]), str(r["dieu_so"])) for r in rows)
    out: list[dict] = []
    for r in rows:
        rec = dict(r)
        if rec["qa_id"] in fixed_map:
            rec["question"] = fixed_map[rec["qa_id"]]
        if VAGUE_SELF_REF_RE.search(rec.get("question") or ""):
            art_key = (str(rec["so_hieu"]), str(rec["dieu_so"]))
            if article_counts[art_key] > 1:
                article_counts[art_key] -= 1
                continue
        out.append(rec)
    return out


def enrich_v2_schema_for_base_row(row: dict, kb_by_id: dict[str, dict]) -> dict:
    """Bổ sung 4 cột Schema v2.0 tương thích ngược cho bản ghi v1.0 sẵn có."""
    rec = dict(row)
    cid = rec["chunk_id"]
    ev_ids = rec.get("evidence_chunk_ids") or [cid]
    combined_raw = "\n".join((kb_by_id[c].get("raw_text") or "") for c in ev_ids if c in kb_by_id)

    rec["question"] = clean_surface_text(fix_vietnamese_law_names(rec.get("question") or ""))
    rec["short_answer"] = clean_surface_text(fix_vietnamese_law_names(rec.get("short_answer") or ""))
    rec["answer"] = normalize_three_part_answer(rec.get("answer") or "")
    rec["law_name"] = canonical_law_name(str(rec.get("so_hieu") or ""), str(rec.get("law_name") or ""))
    rec["evidence_chunk_ids"] = ev_ids
    rec["hop_type"] = rec.get("hop_type") or ("multi_hop" if len(ev_ids) > 1 else "single_hop")
    rec["query_origin"] = rec.get("query_origin") or "synthetic"
    rec["lexical_overlap"] = compute_lexical_overlap(rec["question"], combined_raw)
    return rec


def finalize_upgraded_datasets(
    base_train: list[dict],
    base_test: list[dict],
    kb_rows: list[dict],
    kb_by_id: dict[str, dict],
    low_overlap_rows: list[dict],
    multihop_rows: list[dict],
    *,
    client,
    model_name: str,
    retries: int,
    cooldown_until: dict[str, float],
    cooldown_lock: threading.Lock,
    logger: logging.Logger,
) -> dict:
    # 1. Dọn sạch các câu tự quy chiếu mờ trên base train & test
    clean_tr = [
        enrich_v2_schema_for_base_row(r, kb_by_id)
        for r in clean_vague_self_refs_in_base(
            base_train,
            kb_by_id,
            client=client,
            model_name=model_name,
            retries=retries,
            cooldown_until=cooldown_until,
            cooldown_lock=cooldown_lock,
            logger=logger,
        )
    ]
    clean_te = [
        enrich_v2_schema_for_base_row(r, kb_by_id)
        for r in clean_vague_self_refs_in_base(
            base_test,
            kb_by_id,
            client=client,
            model_name=model_name,
            retries=retries,
            cooldown_until=cooldown_until,
            cooldown_lock=cooldown_lock,
            logger=logger,
        )
    ]

    valid_human_qa = load_jsonl(CACHE_DIR / "valid_human_qa.jsonl")

    # 2. Phân luồng rõ ràng không rò rỉ (Zero Data Leakage):
    # - `test_real_queries.jsonl`: Tất cả câu hỏi thật do con người viết thuộc `test_benchmark`
    test_real_queries = [r for r in valid_human_qa if r.get("split_origin") == "test_benchmark"]

    # - Câu hỏi thật của con người thuộc `train_seed` -> gộp vào `train.jsonl`
    human_train_rows = []
    for r in valid_human_qa:
        if r.get("split_origin") == "train_seed":
            item = {k: v for k, v in r.items() if k not in ("split_origin", "alignment")}
            human_train_rows.append(item)

    # - Low-overlap expansion -> tách theo `split_target`
    lowov_train = [{k: v for k, v in r.items() if k != "split_target"} for r in low_overlap_rows if r["split_target"] == "train"]
    lowov_test = [{k: v for k, v in r.items() if k != "split_target"} for r in low_overlap_rows if r["split_target"] == "test"]

    # - Multi-Hop -> train gộp vào `train.jsonl`, test xuất ra `test_multihop.jsonl` (+ gộp cả câu multi-hop thật của người ở test)
    mh_train = [{k: v for k, v in r.items() if k != "split_target"} for r in multihop_rows if r["split_target"] == "train"]
    mh_test_synth = [{k: v for k, v in r.items() if k != "split_target"} for r in multihop_rows if r["split_target"] == "test"]
    mh_test_human = [r for r in test_real_queries if r.get("hop_type") == "multi_hop"]
    test_multihop = mh_test_human + mh_test_synth

    final_train = clean_tr + human_train_rows + lowov_train + mh_train
    final_test = clean_te + lowov_test

    # 3. Kiểm tra cứng chống Data Leakage trên toàn bộ `evidence_chunk_ids` và cấp Điều `(so_hieu, dieu_so)`
    train_dieu_all: set[tuple[str, str]] = set()
    for r in final_train:
        for cid in r["evidence_chunk_ids"]:
            kb = kb_by_id[cid]
            train_dieu_all.add((str(kb["so_hieu"]), str(kb["dieu_so"])))

    test_dieu_all: set[tuple[str, str]] = set()
    for r in final_test + test_real_queries + test_multihop:
        for cid in r["evidence_chunk_ids"]:
            kb = kb_by_id[cid]
            test_dieu_all.add((str(kb["so_hieu"]), str(kb["dieu_so"])))

    overlap_dieu = train_dieu_all & test_dieu_all
    if overlap_dieu:
        raise RuntimeError(f"PHAT HIEN DATA LEAKAGE CAP DIEU GIUA TRAIN VA TEST: {len(overlap_dieu)} Dieu!")

    # 4. Ghi xuất bộ dữ liệu nâng cấp v2.0
    write_jsonl(final_train, DATASET_DIR / "train.jsonl")
    write_jsonl(final_test, DATASET_DIR / "test.jsonl")
    write_jsonl(test_real_queries, DATASET_DIR / "test_real_queries.jsonl")
    write_jsonl(test_multihop, DATASET_DIR / "test_multihop.jsonl")

    all_combined = final_train + final_test
    kb_dieu = {(str(r["so_hieu"]), str(r["dieu_so"])) for r in kb_rows}
    cov_dieu = train_dieu_all | test_dieu_all

    stats = {
        "phase": "4.6_upgraded_v2",
        "total_main_qa": len(all_combined),
        "train_count": len(final_train),
        "test_count": len(final_test),
        "test_real_queries_count": len(test_real_queries),
        "test_multihop_count": len(test_multihop),
        "article_overlap_between_train_and_all_tests": len(overlap_dieu),
        "article_coverage": {
            "covered_dieu": len(kb_dieu & cov_dieu),
            "total_dieu": len(kb_dieu),
            "coverage_pct": round(100.0 * len(kb_dieu & cov_dieu) / max(1, len(kb_dieu)), 2),
        },
        "by_hop_type_train": dict(Counter(r["hop_type"] for r in final_train)),
        "by_query_origin_train": dict(Counter(r["query_origin"] for r in final_train)),
        "by_query_origin_all_tests": dict(
            Counter(r["query_origin"] for r in (final_test + test_real_queries + test_multihop))
        ),
        "lexical_overlap_summary_pct": {
            "synthetic_test_median": round(
                100.0 * median([r["lexical_overlap"] for r in final_test if r["query_origin"] == "synthetic"]), 2
            ),
            "low_overlap_expanded_mean": round(
                100.0 * sum(r["lexical_overlap"] for r in low_overlap_rows) / max(1, len(low_overlap_rows)), 2
            )
            if low_overlap_rows
            else None,
            "human_real_queries_mean": round(
                100.0 * sum(r["lexical_overlap"] for r in test_real_queries) / max(1, len(test_real_queries)), 2
            )
            if test_real_queries
            else None,
            "multihop_mean": round(
                100.0 * sum(r["lexical_overlap"] for r in multihop_rows) / max(1, len(multihop_rows)), 2
            )
            if multihop_rows
            else None,
        },
        "vague_self_ref_remaining": sum(
            1 for r in (final_train + final_test + test_real_queries + test_multihop) if VAGUE_SELF_REF_RE.search(r["question"])
        ),
    }
    (DATASET_DIR / "qa_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "=== HOAN TAT NANG CAP DATASET v2.0 ===\n"
        "  - train.jsonl             : %d mau (hop=%s | origin=%s)\n"
        "  - test.jsonl              : %d mau\n"
        "  - test_real_queries.jsonl : %d mau (cau hoi con nguoi that, mean_overlap=%s%%)\n"
        "  - test_multihop.jsonl     : %d mau (da dieu luat)\n"
        "  - Do phu Dieu             : %d/%d (%.2f%%) | Leakage=%d | Vague self-ref con=%d",
        len(final_train),
        stats["by_hop_type_train"],
        stats["by_query_origin_train"],
        len(final_test),
        len(test_real_queries),
        stats["lexical_overlap_summary_pct"]["human_real_queries_mean"],
        len(test_multihop),
        stats["article_coverage"]["covered_dieu"],
        stats["article_coverage"]["total_dieu"],
        stats["article_coverage"]["coverage_pct"],
        len(overlap_dieu),
        stats["vague_self_ref_remaining"],
    )
    return stats


# ---------------------------------------------------------------------------
# CLI & Main Orchestrator
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chang 2 (Phase 4.6): Kiem dinh cau hoi con nguoi, mo rong Low-Overlap & sinh Multi-Hop QA"
    )
    p.add_argument(
        "--phase",
        choices=("triage", "expand", "multihop", "finalize", "all"),
        default="triage",
        help="Pha can chay: triage (mac dinh: kiem dinh 67 cau con nguoi truoc) | expand | multihop | finalize | all",
    )
    p.add_argument("--expand-count", type=int, default=240, help="So chunk muc tieu cho Pha 2B Low-Overlap (mac dinh: 240)")
    p.add_argument("--max-overlap", type=float, default=0.55, help="Nguong tran lexical_overlap cho Pha 2B (mac dinh: 0.55)")
    p.add_argument("--multihop-pairs", type=int, default=180, help="So cap dieu luat cho Pha 2C Multi-Hop (mac dinh: 180 -> ~360 Q&A)")
    p.add_argument("--batch-size", type=int, default=6, help="So muc gom trong 1 request Gemini (mac dinh: 6)")
    p.add_argument("--workers", type=int, default=2, help="So luong goi Gemini song song (mac dinh: 2)")
    p.add_argument("--model", default=None, help=f"Ten model Gemini (mac dinh doc .env hoac {DEFAULT_MODEL})")
    p.add_argument("--retries", type=int, default=2, help="So lan thu lai khi gap 503/timeout")
    p.add_argument("--seed", type=int, default=42, help="Random seed co dinh")
    p.add_argument("--no-api", action="store_true", help="Chi tổng hợp từ cache đã có, không gọi thêm Gemini API")
    p.add_argument("--verbose", action="store_true", help="Bat debug log")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)
    load_env_file(ENV_FILE)

    kb_rows = load_jsonl(KB_PATH)
    kb_by_id = {r["chunk_id"]: r for r in kb_rows}

    # Để chạy lại idempotent nhiều lần, chỉ lấy tập gốc `query_origin == "synthetic"` (hoặc chưa gắn cờ) làm base
    raw_train = [r for r in load_jsonl(DATASET_DIR / "train.jsonl") if r.get("query_origin", "synthetic") == "synthetic"]
    raw_test = [r for r in load_jsonl(DATASET_DIR / "test.jsonl") if r.get("query_origin", "synthetic") == "synthetic"]
    train_articles = {(str(r["so_hieu"]), str(r["dieu_so"])) for r in raw_train}
    test_articles = {(str(r["so_hieu"]), str(r["dieu_so"])) for r in raw_test}

    client = None
    model_name = args.model or (os.environ.get("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL
    if not args.no_api:
        api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            logger.error("Chua cau hinh GEMINI_API_KEY hop le trong %s", ENV_FILE)
            return 1
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=90_000),
        )

    cooldown_until: dict[str, float] = {}
    cooldown_lock = threading.Lock()

    topic_catalog = load_topic_catalog(HUMAN_DIR)
    submissions = load_raw_human_submissions(HUMAN_DIR, topic_catalog)

    if args.phase in ("triage", "all"):
        run_phase_2a_triage(
            submissions,
            kb_by_id,
            client=client,
            model_name=model_name,
            batch_size=args.batch_size,
            workers=args.workers,
            retries=args.retries,
            cooldown_until=cooldown_until,
            cooldown_lock=cooldown_lock,
            logger=logger,
        )
        if args.phase == "triage":
            return 0

    low_overlap_rows: list[dict] = []
    if args.phase in ("expand", "all", "finalize"):
        low_overlap_rows = run_phase_2b_low_overlap_expansion(
            kb_rows,
            kb_by_id,
            train_articles,
            test_articles,
            client=client if args.phase in ("expand", "all") else None,
            model_name=model_name,
            target_count=args.expand_count,
            max_overlap=args.max_overlap,
            batch_size=args.batch_size,
            workers=args.workers,
            retries=args.retries,
            seed=args.seed,
            cooldown_until=cooldown_until,
            cooldown_lock=cooldown_lock,
            logger=logger,
        )
        if args.phase == "expand":
            return 0

    multihop_rows: list[dict] = []
    if args.phase in ("multihop", "all", "finalize"):
        emb_path = INDEX_DIR / "kb_embeddings.npy"
        if not emb_path.exists():
            logger.error("Khong tim thay %s cho Pha 2C.", emb_path)
            return 1
        kb_embeddings = np.asarray(np.load(emb_path), dtype=np.float32)
        multihop_rows = run_phase_2c_multihop(
            kb_rows,
            kb_by_id,
            kb_embeddings,
            train_articles,
            test_articles,
            client=client if args.phase in ("multihop", "all") else None,
            model_name=model_name,
            total_pairs=args.multihop_pairs,
            batch_size=max(1, args.batch_size // 2),
            workers=args.workers,
            retries=args.retries,
            cooldown_until=cooldown_until,
            cooldown_lock=cooldown_lock,
            logger=logger,
        )
        if args.phase == "multihop":
            return 0

    if args.phase in ("finalize", "all"):
        finalize_upgraded_datasets(
            raw_train,
            raw_test,
            kb_rows,
            kb_by_id,
            low_overlap_rows,
            multihop_rows,
            client=client,
            model_name=model_name,
            retries=args.retries,
            cooldown_until=cooldown_until,
            cooldown_lock=cooldown_lock,
            logger=logger,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
