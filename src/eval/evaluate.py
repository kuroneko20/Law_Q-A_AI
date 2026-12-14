"""
Pipeline II — Stage 8A: Bộ Chấm điểm Đa tầng Tự động (Base Qwen2.5 vs RAFT QLoRA).

Chạy hoàn toàn trên CPU máy cá nhân (< 5 giây), đọc:
  - `data/eval/eval_inputs.jsonl` (sinh từ `src/eval/prepare_eval_inputs.py`)
  - `data/eval/eval_preds_raft.jsonl` (sinh trên Colab Pro)
  - `data/eval/eval_preds_base.jsonl` (tùy chọn, sinh trên Colab Pro để đối chứng Base vs RAFT)
  - `data/structured/legal_kb.jsonl` (nguồn sự thật đối chiếu Numeric Factuality)

Đo tách bạch 6 nhóm chỉ số theo chuẩn LegalBench-RAG & ALQAC trên từng lát cắt
(`test`, `test_real_clean`, `test_real_raw`, `test_multihop`, `test_abstention`) và phân tầng
theo `retrieval_status` (`all` vs `full_hit` vs `miss`):
  1. IRAC 3-Part Compliance & Clean Output (0% CJK / 0% repetition loop)
  2. Yes/No Accuracy & Macro-F1 (ALQAC Task 2)
  3. Citation Accuracy 3 mức (Article-Only, Multi-Hop Full vs Partial, Exact Statute + Year & Year-Glitch Rate)
  4. Numeric Factuality (chuẩn hóa VND & thời hạn tù, đối chiếu trực tiếp `legal_kb.jsonl`)
  5. True Abstention Rate (Out-of-Scope & Retrieval-Miss) vs False Refusal / Over-Refusal Rate (`full_hit`)
  6. Bảng đối chứng Delta (`RAFT - Base`) -> xuất JSON + Error Analysis + `docs/reports/v21/stage8_evaluation_report.md`
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import KB_PATH
from src.common.io_utils import load_jsonl, setup_logging, write_jsonl
from src.common.text_utils import canonical_law_name
from src.training.prompt_templates import is_abstention_response as raft_is_abstention

DEFAULT_EVAL_DIR = BASE_DIR / "data" / "eval"
DEFAULT_INPUTS_PATH = DEFAULT_EVAL_DIR / "eval_inputs.jsonl"
DEFAULT_RAFT_PREDS = DEFAULT_EVAL_DIR / "eval_preds_raft.jsonl"
DEFAULT_BASE_PREDS = DEFAULT_EVAL_DIR / "eval_preds_base.jsonl"
DEFAULT_REPORT_JSON = DEFAULT_EVAL_DIR / "stage8_eval_report.json"
DEFAULT_ERROR_JSONL = DEFAULT_EVAL_DIR / "stage8_error_analysis.jsonl"
DEFAULT_REPORT_MD = BASE_DIR / "docs" / "reports" / "v21" / "stage8_evaluation_report.md"

# ---------------------------------------------------------------------------
# Regex kiểm định chất lượng đầu ra
# ---------------------------------------------------------------------------
RE_IRAC_CONCL = re.compile(r"\*\*Kết luận[^*]*:\*\*", re.IGNORECASE)
RE_IRAC_BASIS = re.compile(r"\*\*Căn cứ pháp lý[^*]*:\*\*", re.IGNORECASE)
RE_IRAC_EXPL = re.compile(r"\*\*Giải thích[^*]*:\*\*", re.IGNORECASE)
RE_CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

# Mở rộng nhận diện từ chối công bằng cho cả Base Qwen2.5 lẫn RAFT QLoRA
BROAD_ABSTENTION_RE = re.compile(
    r"(chưa có đủ (thông tin|căn cứ)|chưa đủ căn cứ|không đủ thông tin|"
    r"không tìm thấy (điều khoản|thông tin|quy định)|không thể kết luận|"
    r"từ chối suy đoán|chưa có thông tin đầy đủ|không xác định được điều luật|"
    r"tài liệu (được cung cấp |đính kèm )?(không|chưa) (đề cập|nêu|quy định|chứa)|"
    r"không có thông tin (về|liên quan|trực tiếp)|chưa (được )?quy định trong (các )?tài liệu|"
    r"ngoài phạm vi (các )?tài liệu|cơ sở dữ liệu (hiện tại )?(không|chưa) có)",
    re.IGNORECASE,
)

# Bắt năm 4 chữ số hợp lệ (1990..2035) và năm bị vỡ chữ số (như 224, 2224)
RE_SO_HIEU = re.compile(r"\b(\d{1,4})\s*/\s*(\d{3,4})\s*/\s*([A-ZĐa-zđ0-9\-]+)\b")
RE_YEAR_4 = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
RE_GLITCH_YEAR = re.compile(
    r"(?:"
    r"\b\d{1,4}\s*/\s*(?:224|2224|202\d{2})\s*/\s*(?:QH\d+|NĐ-CP|ND-CP)\b"
    r"|(?:Luật|Bộ luật|Nghị định)[^.\n]{1,60}\b(?:224|2224)\b"
    r")",
    re.IGNORECASE,
)


def is_abstention(text: str) -> bool:
    """Nhận diện câu trả lời từ chối (công bằng cho cả RAFT và Base Qwen2.5)."""
    return raft_is_abstention(text) or bool(BROAD_ABSTENTION_RE.search(text or ""))


def has_irac_3_parts(text: str) -> bool:
    t = text or ""
    return bool(RE_IRAC_CONCL.search(t) and RE_IRAC_BASIS.search(t) and RE_IRAC_EXPL.search(t))


def has_cjk_chars(text: str) -> bool:
    return bool(RE_CJK.search(text or ""))


def has_repetition_loop(text: str, min_chunk: int = 32, min_repeats: int = 3) -> bool:
    """Phát hiện lỗi lặp vô hạn (đoạn >= 32 ký tự lặp >= 3 lần liên tiếp hoặc trong cùng câu trả lời)."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    if len(t) < min_chunk * min_repeats:
        return False
    # Kiểm tra trực tiếp n-gram câu / dòng lặp >= 3 lần
    sentences = [s.strip() for s in re.split(r"[\n.!?]+", t) if len(s.strip()) >= min_chunk]
    counts = Counter(sentences)
    if any(c >= min_repeats for c in counts.values()):
        return True
    # Fallback regex bắt chuỗi lặp sát nhau kể cả không có dấu chấm
    return bool(re.search(r"(.{32,120}?)\1{2,}", t))


# ---------------------------------------------------------------------------
# Trích xuất Yes/No (ALQAC Task 2)
# ---------------------------------------------------------------------------
def extract_yes_no_label(text: str) -> str:
    """Trích xuất nhãn `'Có'`, `'Không'`, `'ABSTAIN'`, hoặc `'UNKNOWN'` từ câu trả lời."""
    t = (text or "").strip()
    if not t:
        return "UNKNOWN"
    if is_abstention(t):
        return "ABSTAIN"

    # Ưu tiên phần ngay sau tiêu đề **Kết luận...:**
    m_concl = RE_IRAC_CONCL.search(t)
    head = t[m_concl.end() : m_concl.end() + 220].strip() if m_concl else t[:220].strip()
    # Lấy dòng/câu đầu tiên của phần kết luận
    first_line = head.split("\n")[0].strip()
    first_line_clean = re.sub(r'^[\s"\'\-–•:*]+', "", first_line)

    if re.match(r"^(?:Có|Đúng|Chính\s+xác)\b", first_line_clean, re.IGNORECASE):
        # Loại trừ câu mở đầu mơ hồ kiểu "Có thể chưa đủ..."
        if not re.match(r"^Có\s+thể\s+(chưa|không)", first_line_clean, re.IGNORECASE):
            return "Có"
    if re.match(r"^(?:Không|Sai)\b", first_line_clean, re.IGNORECASE):
        return "Không"

    # Cắt mệnh đề ngoại lệ cuối câu để tránh bắt nhầm chữ "không" ở điều kiện phụ
    first_sent = re.split(r"[.!?]", first_line_clean)[0]
    first_sent_core = re.sub(r",\s*(?:trừ\s+trường\s+hợp|ngoại\s+trừ)\b.*$", "", first_sent, flags=re.IGNORECASE).lower()
    if re.search(
        r"\b(không được|không phải|không bị|không có quyền|bị cấm|nghiêm cấm|không áp dụng|không thuộc|"
        r"không đúng|không hợp pháp|không hợp lệ|không bắt buộc|không cần|không có nghĩa vụ|"
        r"không còn hiệu lực|hết hiệu lực|không có giá trị|không chịu trách nhiệm|không thể)\b",
        first_sent_core,
    ):
        return "Không"
    if re.search(
        r"(?:\b(?:được phép|được quyền|có quyền|phải chịu|bị xử phạt|bị phạt|có thể bị|có trách nhiệm|"
        r"phải thực hiện|là hành vi vi phạm|bắt buộc phải|bắt buộc|có nghĩa vụ|được hưởng|"
        r"được coi là|được công nhận|thuộc phạm vi điều chỉnh|thuộc phạm vi|có hiệu lực|"
        r"nằm trong danh mục|có thể được|có thể ra quyết định|có thể bảo đảm|có thể có)\b|^cần\s+)",
        first_sent_core,
    ):
        return "Có"
    return "UNKNOWN"


def compute_yes_no_metrics(gold_labels: list[str], pred_labels: list[str]) -> dict[str, Any]:
    """Tính Accuracy và Macro-F1 (2 lớp `'Có'` và `'Không'`) chuẩn ALQAC."""
    n = len(gold_labels)
    if n == 0:
        return {"count": 0, "accuracy": None, "macro_f1": None, "abstained": 0, "unknown": 0}

    correct = sum(1 for g, p in zip(gold_labels, pred_labels) if g == p)
    abstained = sum(1 for p in pred_labels if p == "ABSTAIN")
    unknown = sum(1 for p in pred_labels if p == "UNKNOWN")

    f1s: list[float] = []
    for cls in ("Có", "Không"):
        tp = sum(1 for g, p in zip(gold_labels, pred_labels) if g == cls and p == cls)
        fp = sum(1 for g, p in zip(gold_labels, pred_labels) if g != cls and p == cls)
        fn = sum(1 for g, p in zip(gold_labels, pred_labels) if g == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

    return {
        "count": n,
        "accuracy": round(correct / n, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "abstained": abstained,
        "unknown": unknown,
    }


# ---------------------------------------------------------------------------
# Kiểm định Trích dẫn Điều luật & Số hiệu/Năm văn bản
# ---------------------------------------------------------------------------
def _extract_doc_year(law_name: str, so_hieu: str) -> Optional[str]:
    m_sh = RE_SO_HIEU.search(so_hieu or "")
    if m_sh:
        return m_sh.group(2)
    m_yr = RE_YEAR_4.search(law_name or "")
    return m_yr.group(1) if m_yr else None


def _normalize_law_core(law_name: str) -> str:
    """Lấy phần tên lõi văn bản (bỏ số hiệu trong ngoặc & năm) để đối chiếu linh hoạt."""
    s = re.sub(r"\([^)]*\)", "", law_name or "")
    s = RE_YEAR_4.sub("", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def evaluate_citations(pred_text: str, gold_evidences: list[dict], context_text: str = "") -> dict[str, Any]:
    """
    Chấm trích dẫn theo 3 mức trung thực:
    - `article_full_match`: khớp 100% số `Điều` của `gold_evidences`.
    - `article_partial_match`: khớp >= 1 số `Điều`.
    - `exact_statute_year_match`: khớp đủ cả số `Điều` lẫn số hiệu hoặc tên luật + đúng năm ban hành.
    - `has_year_glitch`: phát hiện vỡ năm (`224`, `2224`) hoặc năm số hiệu không có trong context.
    """
    t = pred_text or ""
    if not gold_evidences:
        return {
            "article_full_match": None,
            "article_partial_match": None,
            "exact_statute_year_match": None,
            "has_year_glitch": bool(RE_GLITCH_YEAR.search(t)),
        }

    # Loại trùng theo cặp (so_hieu, dieu_so) phòng trường hợp 2 khoản cùng 1 Điều
    unique_evs: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    for ev in gold_evidences:
        key = (str(ev.get("so_hieu") or "").upper(), str(ev.get("dieu_so") or "").strip())
        if key not in seen_keys and key[1]:
            seen_keys.add(key)
            unique_evs.append(ev)

    if not unique_evs:
        return {
            "article_full_match": None,
            "article_partial_match": None,
            "exact_statute_year_match": None,
            "has_year_glitch": bool(RE_GLITCH_YEAR.search(t)),
        }

    t_lower = t.lower()
    art_hits = 0
    exact_hits = 0

    for ev in unique_evs:
        dieu_so = str(ev.get("dieu_so") or "").strip()
        so_hieu = str(ev.get("so_hieu") or "").strip()
        law_name = canonical_law_name(so_hieu, ev.get("law_name"))

        # Khớp chính xác Điều X (tránh Điều 5 khớp nhầm Điều 50)
        art_re = re.compile(rf"\bđiều\s+0*{re.escape(dieu_so)}(?![0-9a-zA-Z])", re.IGNORECASE)
        art_ok = bool(art_re.search(t))
        if art_ok:
            art_hits += 1

        # Khớp đúng số hiệu hoặc tên lõi + năm chuẩn
        statute_ok = False
        if so_hieu and so_hieu.lower() in t_lower:
            statute_ok = True
        else:
            core = _normalize_law_core(law_name)
            year = _extract_doc_year(law_name, so_hieu)
            if core and core in t_lower:
                if not year or re.search(rf"\b{re.escape(year)}\b", t):
                    statute_ok = True
            elif so_hieu:
                # Chấp nhận dạng rút gọn "Nghị định 168/2024" nếu có số/năm đầu của so_hieu
                m_sh = RE_SO_HIEU.search(so_hieu)
                if m_sh and f"{m_sh.group(1)}/{m_sh.group(2)}" in t:
                    statute_ok = True

        if art_ok and statute_ok:
            exact_hits += 1

    # Phát hiện lỗi vỡ chữ số năm (vd 224, 2224, hoặc 168/2022 thay vì 168/2024 khi 168/2022 không có trong context)
    glitch = bool(RE_GLITCH_YEAR.search(t))
    if not glitch and context_text:
        ctx_sh = {f"{m.group(1)}/{m.group(2)}" for m in RE_SO_HIEU.finditer(context_text)}
        ctx_nums = {m.group(1) for m in RE_SO_HIEU.finditer(context_text)}
        for m in RE_SO_HIEU.finditer(t):
            num, yr = m.group(1), m.group(2)
            pair = f"{num}/{yr}"
            # Nếu cùng số văn bản (vd 168) có trong context nhưng khác năm (2022 vs 2024) -> year glitch!
            if num in ctx_nums and pair not in ctx_sh:
                glitch = True
                break

    return {
        "article_full_match": art_hits == len(unique_evs),
        "article_partial_match": art_hits >= 1,
        "exact_statute_year_match": (exact_hits == len(unique_evs)) and (not glitch),
        "has_year_glitch": glitch,
    }


# ---------------------------------------------------------------------------
# Kiểm định Numeric Factuality (Chuẩn hóa VND & Thời hạn tù)
# ---------------------------------------------------------------------------
def _parse_vn_number(num_str: str) -> Optional[float]:
    s = num_str.strip()
    if not s:
        return None
    # Dạng có dấu chấm ngăn hàng nghìn kiểu 2.000.000 hoặc 500.000
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        return float(s.replace(".", ""))
    # Dạng thập phân kiểu 2,5 hoặc 2.5
    s_norm = s.replace(",", ".")
    try:
        return float(s_norm)
    except ValueError:
        return None


def extract_money_values_vnd(text: str) -> set[int]:
    """Trích xuất mọi giá trị tiền tệ và chuẩn hóa về đơn vị `VND` (hỗ trợ cả khoảng 'từ 2 đến 3 triệu')."""
    t = text or ""
    vals: set[int] = set()

    # 1. Khoảng tiền dùng chung đơn vị ở vế sau: "từ 2 đến 3 triệu đồng", "500 đến 800 nghìn đồng"
    range_re = re.compile(
        r"(?:từ\s+)?(\d+(?:[.,]\d+)?)\s*(?:đến|tới|-|–)\s*(\d+(?:[.,]\d+)?)\s*(tỷ|triệu|nghìn|ngàn)(?:\s*đồng)?",
        re.IGNORECASE,
    )
    for m in range_re.finditer(t):
        mult = {"tỷ": 1_000_000_000, "triệu": 1_000_000, "nghìn": 1_000, "ngàn": 1_000}[m.group(3).lower()]
        for g in (m.group(1), m.group(2)):
            num = _parse_vn_number(g)
            if num is not None and num > 0:
                vals.add(int(round(num * mult)))

    # 2. Mốc đơn có đơn vị tỷ / triệu / nghìn / ngàn
    unit_re = re.compile(
        r"(\d+(?:[.,]\d+)?)\s*(tỷ|triệu|nghìn|ngàn)(?:\s*đồng)?",
        re.IGNORECASE,
    )
    for m in unit_re.finditer(t):
        mult = {"tỷ": 1_000_000_000, "triệu": 1_000_000, "nghìn": 1_000, "ngàn": 1_000}[m.group(2).lower()]
        num = _parse_vn_number(m.group(1))
        if num is not None and num > 0:
            vals.add(int(round(num * mult)))

    # 3. Mốc đầy đủ theo đồng: "2.000.000 đồng", "500.000 đ", "10.000.000 VND"
    dong_re = re.compile(
        r"(\d{1,3}(?:\.\d{3})+|\d{4,})\s*(?:đồng|vnd|vnđ|\bđ\b)",
        re.IGNORECASE,
    )
    for m in dong_re.finditer(t):
        num = _parse_vn_number(m.group(1))
        if num is not None and num >= 1000:
            vals.add(int(round(num)))

    return vals


def extract_prison_durations(text: str) -> set[str]:
    """Trích xuất mọi mốc thời hạn tù / cải tạo (chuẩn hóa về tháng hoặc nhãn đặc biệt)."""
    t = text or ""
    vals: set[str] = set()

    if re.search(r"tù\s+chung\s+thân", t, re.IGNORECASE):
        vals.add("life")
    if re.search(r"tử\s+hình", t, re.IGNORECASE):
        vals.add("death")

    # Khoảng chung đơn vị: "từ 02 đến 07 năm", "từ 6 đến 24 tháng"
    range_re = re.compile(
        r"(?:từ\s+)?0*(\d+)\s*(?:đến|tới|-|–)\s*0*(\d+)\s*(năm|tháng)",
        re.IGNORECASE,
    )
    for m in range_re.finditer(t):
        unit = m.group(3).lower()
        mult = 12 if unit == "năm" else 1
        for g in (m.group(1), m.group(2)):
            v = int(g)
            if 0 < v <= 600:
                vals.add(f"{v * mult}m")

    # Mốc đơn: "06 tháng", "03 năm", "20 năm"
    single_re = re.compile(r"\b0*(\d{1,3})\s*(năm|tháng)\b", re.IGNORECASE)
    for m in single_re.finditer(t):
        v = int(m.group(1))
        unit = m.group(2).lower()
        # Bỏ qua năm lịch (vd 2024) hoặc số 0
        if v <= 0 or (unit == "năm" and v > 50):
            continue
        mult = 12 if unit == "năm" else 1
        vals.add(f"{v * mult}m")

    return vals


def evaluate_numeric_factuality(
    pred_text: str,
    question_type: str,
    evidence_ids: list[str],
    kb_map: dict[str, dict],
) -> Optional[bool]:
    """
    Đối chiếu con số tiền phạt (`fine_inquiry`), thời hạn tù (`prison_inquiry`), hoặc cả hai (`broad_sanction_inquiry`)
    trong câu trả lời với văn bản nguồn `legal_kb.jsonl`. Trả về `None` nếu mẫu không thuộc nhóm truy vấn số liệu.
    """
    if question_type not in ("fine_inquiry", "prison_inquiry", "broad_sanction_inquiry"):
        return None

    source_chunks = [kb_map[cid] for cid in evidence_ids if cid in kb_map]
    if not source_chunks:
        return None

    source_blob = "\n".join(
        " ".join(
            str(d.get(k) or "")
            for k in ("raw_text", "fine_range", "prison_range", "additional_penalty")
        )
        for d in source_chunks
    )

    if question_type == "fine_inquiry":
        src_nums = extract_money_values_vnd(source_blob)
        if not src_nums:
            return None
        if is_abstention(pred_text):
            return False
        pred_nums = extract_money_values_vnd(pred_text)
        return bool(pred_nums) and pred_nums.issubset(src_nums)

    if question_type == "prison_inquiry":
        src_durs = extract_prison_durations(source_blob)
        if not src_durs:
            return None
        if is_abstention(pred_text):
            return False
        pred_durs = extract_prison_durations(pred_text)
        return bool(pred_durs) and pred_durs.issubset(src_durs)

    # broad_sanction_inquiry: mọi số tiền & án tù model nêu phải khớp nguồn và không bỏ sót nếu nguồn có
    src_nums = extract_money_values_vnd(source_blob)
    src_durs = extract_prison_durations(source_blob)
    if not src_nums and not src_durs:
        return None
    if is_abstention(pred_text):
        return False
    pred_nums = extract_money_values_vnd(pred_text)
    pred_durs = extract_prison_durations(pred_text)
    if pred_nums and not pred_nums.issubset(src_nums):
        return False
    if pred_durs and not pred_durs.issubset(src_durs):
        return False
    if not pred_nums and not pred_durs:
        return False
    return True


ADD_PENALTY_FACETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tru_diem_gplx", re.compile(r"trừ\s*(?:\d+\s*)?điểm", re.IGNORECASE)),
    ("tuoc_gplx", re.compile(r"tước\s+(?:quyền\s+sử\s+dụng\s+)?(?:giấy\s+phép|bằng\s+lái|chứng\s+chỉ)", re.IGNORECASE)),
    ("tich_thu", re.compile(r"tịch\s+thu", re.IGNORECASE)),
    ("cam_hanh_nghe", re.compile(r"cấm\s+(?:đảm\s+nhiệm|hành\s+nghề|làm\s+công\s+việc)", re.IGNORECASE)),
    ("boi_thuong", re.compile(r"(?:bồi\s+thường|đền\s+bù)", re.IGNORECASE)),
    ("khoi_phuc", re.compile(r"khôi\s+phục", re.IGNORECASE)),
    ("thu_hoi", re.compile(r"thu\s+hồi", re.IGNORECASE)),
    ("dinh_chi", re.compile(r"đình\s+chỉ", re.IGNORECASE)),
    ("vo_hieu", re.compile(r"vô\s+hiệu", re.IGNORECASE)),
    ("hoan_tra", re.compile(r"hoàn\s+trả", re.IGNORECASE)),
    ("cai_tao_kgg", re.compile(r"cải\s+tạo\s+không\s+giam\s+giữ", re.IGNORECASE)),
    ("truong_giao_duong", re.compile(r"trường\s+giáo\s+dưỡng", re.IGNORECASE)),
)


def evaluate_broad_sanction_completeness(
    pred_text: str,
    gold_answer: str,
    question_type: str,
) -> Optional[float]:
    """Đo mức độ phủ đủ tiền phạt, khung tù và hình phạt bổ sung cho câu hỏi khái quát toàn Điều."""
    if question_type != "broad_sanction_inquiry":
        return None
    if is_abstention(pred_text):
        return 0.0

    facet_scores: list[float] = []
    gold_money = extract_money_values_vnd(gold_answer)
    if gold_money:
        pred_money = extract_money_values_vnd(pred_text)
        facet_scores.append(len(gold_money & pred_money) / len(gold_money))

    gold_prison = extract_prison_durations(gold_answer)
    if gold_prison:
        pred_prison = extract_prison_durations(pred_text)
        facet_scores.append(len(gold_prison & pred_prison) / len(gold_prison))

    gold_add = {name for name, rx in ADD_PENALTY_FACETS if rx.search(gold_answer or "")}
    if gold_add:
        pred_add = {name for name, rx in ADD_PENALTY_FACETS if rx.search(pred_text or "")}
        facet_scores.append(len(gold_add & pred_add) / len(gold_add))

    if not facet_scores:
        return 1.0 if len((pred_text or "").strip()) >= 80 else 0.0
    return round(sum(facet_scores) / len(facet_scores), 4)


# ---------------------------------------------------------------------------
# Đánh giá tổng hợp 1 mô hình trên toàn bộ tập eval
# ---------------------------------------------------------------------------
def _safe_rate(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


def evaluate_single_model(
    eval_inputs: list[dict],
    preds_map: dict[str, dict],
    kb_map: dict[str, dict],
) -> tuple[dict[str, Any], list[dict]]:
    """Chấm điểm toàn diện 1 model và trả về `(summary_report, per_sample_records)`."""
    per_sample: list[dict] = []

    for item in eval_inputs:
        eid = item["eval_id"]
        pred_rec = preds_map.get(eid)
        if pred_rec is None:
            continue

        pred_text = str(pred_rec.get("prediction") or "")
        split = item["split"]
        qtype = item["question_type"]
        ret_status = item["retrieval_status"]
        ev_ids = item.get("evidence_chunk_ids") or []
        gold_evs = item.get("gold_evidences") or []
        context_text = str(item["messages"][1]["content"]) if len(item.get("messages", [])) > 1 else ""

        irac_ok = has_irac_3_parts(pred_text)
        cjk_flag = has_cjk_chars(pred_text)
        loop_flag = has_repetition_loop(pred_text)
        clean_ok = (not cjk_flag) and (not loop_flag)
        abstained = is_abstention(pred_text)

        yn_gold: Optional[str] = None
        yn_pred: Optional[str] = None
        if qtype == "yes_no" and str(item.get("short_answer") or "").strip() in ("Có", "Không"):
            yn_gold = str(item["short_answer"]).strip()
            yn_pred = extract_yes_no_label(pred_text)

        cite = evaluate_citations(pred_text, gold_evs, context_text=context_text)
        num_ok = evaluate_numeric_factuality(pred_text, qtype, ev_ids, kb_map)
        broad_comp = evaluate_broad_sanction_completeness(pred_text, str(item.get("gold_answer") or ""), qtype)

        per_sample.append(
            {
                "eval_id": eid,
                "split": split,
                "qa_id": item["qa_id"],
                "question": item["question"],
                "question_type": qtype,
                "hop_type": item.get("hop_type", ""),
                "retrieval_status": ret_status,
                "article_in_train_v3": item.get("article_in_train_v3"),
                "oracle_positions": item.get("oracle_positions", []),
                "irac_ok": irac_ok,
                "has_cjk": cjk_flag,
                "has_loop": loop_flag,
                "clean_ok": clean_ok,
                "abstained": abstained,
                "yn_gold": yn_gold,
                "yn_pred": yn_pred,
                "article_full_match": cite["article_full_match"],
                "article_partial_match": cite["article_partial_match"],
                "exact_statute_year_match": cite["exact_statute_year_match"],
                "has_year_glitch": cite["has_year_glitch"],
                "numeric_faithful": num_ok,
                "broad_completeness": broad_comp,
                "latency_sec": pred_rec.get("latency_sec"),
                "prediction": pred_text,
                "gold_answer": item.get("gold_answer", ""),
            }
        )

    def summarize_group(records: list[dict], *, is_oos_split: bool = False) -> dict[str, Any]:
        n = len(records)
        if n == 0:
            return {"count": 0}

        irac_n = sum(1 for r in records if r["irac_ok"])
        clean_n = sum(1 for r in records if r["clean_ok"])
        cjk_n = sum(1 for r in records if r["has_cjk"])
        loop_n = sum(1 for r in records if r["has_loop"])
        abs_n = sum(1 for r in records if r["abstained"])
        glitch_n = sum(1 for r in records if r["has_year_glitch"])

        out: dict[str, Any] = {
            "count": n,
            "irac_compliance": _safe_rate(irac_n, n),
            "clean_output_rate": _safe_rate(clean_n, n),
            "cjk_error_count": cjk_n,
            "loop_error_count": loop_n,
            "year_glitch_count": glitch_n,
            "year_glitch_rate": _safe_rate(glitch_n, n),
            "abstention_rate": _safe_rate(abs_n, n),
        }

        if is_oos_split:
            out["true_abstention_rate"] = _safe_rate(abs_n, n)
            return out

        # Tách tầng theo retrieval_status
        full_hit_recs = [r for r in records if r["retrieval_status"] == "full_hit"]
        miss_recs = [r for r in records if r["retrieval_status"] == "miss"]
        out["full_hit_count"] = len(full_hit_recs)
        out["miss_count"] = len(miss_recs)
        out["false_refusal_rate_on_full_hit"] = _safe_rate(
            sum(1 for r in full_hit_recs if r["abstained"]), len(full_hit_recs)
        )
        out["graceful_abstention_rate_on_miss"] = _safe_rate(
            sum(1 for r in miss_recs if r["abstained"]), len(miss_recs)
        )

        # Yes/No (End-to-End và Full-Hit)
        yn_all = [r for r in records if r["yn_gold"] is not None]
        yn_hit = [r for r in full_hit_recs if r["yn_gold"] is not None]
        out["yes_no_e2e"] = compute_yes_no_metrics(
            [r["yn_gold"] for r in yn_all], [r["yn_pred"] for r in yn_all]
        )
        out["yes_no_full_hit"] = compute_yes_no_metrics(
            [r["yn_gold"] for r in yn_hit], [r["yn_pred"] for r in yn_hit]
        )

        # Citation Accuracy (End-to-End và Full-Hit)
        for prefix, sub in (("citation_e2e", records), ("citation_full_hit", full_hit_recs)):
            c_sub = [r for r in sub if r["article_full_match"] is not None]
            out[prefix] = {
                "count": len(c_sub),
                "article_full_acc": _safe_rate(sum(1 for r in c_sub if r["article_full_match"]), len(c_sub)),
                "article_partial_acc": _safe_rate(sum(1 for r in c_sub if r["article_partial_match"]), len(c_sub)),
                "exact_statute_year_acc": _safe_rate(
                    sum(1 for r in c_sub if r["exact_statute_year_match"]), len(c_sub)
                ),
            }

        # Numeric Factuality (End-to-End và Full-Hit)
        for prefix, sub in (("numeric_e2e", records), ("numeric_full_hit", full_hit_recs)):
            n_sub = [r for r in sub if r["numeric_faithful"] is not None]
            out[prefix] = {
                "count": len(n_sub),
                "factuality": _safe_rate(sum(1 for r in n_sub if r["numeric_faithful"]), len(n_sub)),
            }

        # Broad Sanction Completeness (chỉ trên broad_sanction_inquiry)
        for prefix, sub in (("broad_completeness_e2e", records), ("broad_completeness_full_hit", full_hit_recs)):
            b_sub = [r["broad_completeness"] for r in sub if r.get("broad_completeness") is not None]
            out[prefix] = round(sum(b_sub) / len(b_sub), 4) if b_sub else None

        return out

    by_split: dict[str, list[dict]] = defaultdict(list)
    for r in per_sample:
        by_split[r["split"]].append(r)

    ordered_splits = (
        "test",
        "test_real_clean",
        "test_real_raw",
        "test_real_public_v3",
        "test_persona_scenario",
        "test_multihop",
        "test_broad_sanction",
        "test_ood_external",
        "test_abstention",
        "test_abstention_v3",
    )
    splits_summary = {}
    for sp in ordered_splits:
        if sp in by_split:
            splits_summary[sp] = summarize_group(
                by_split[sp], is_oos_split=(sp in ("test_abstention", "test_abstention_v3"))
            )

    # Các lát cắt tổng hợp phục vụ báo cáo nghiên cứu v3 Stage 4
    if "test_real_clean" in by_split and "test_real_public_v3" in by_split:
        splits_summary["test_real_v3_combined"] = summarize_group(
            by_split["test_real_clean"] + by_split["test_real_public_v3"], is_oos_split=False
        )
    if "test_ood_external" in by_split:
        unseen_ood = [r for r in by_split["test_ood_external"] if r.get("article_in_train_v3") is False]
        if unseen_ood:
            splits_summary["test_ood_unseen_article"] = summarize_group(unseen_ood, is_oos_split=False)

    # Tổng hợp toàn bộ các lát cắt in-scope
    in_scope = [r for r in per_sample if r["split"] not in ("test_abstention", "test_abstention_v3")]
    report = {
        "total_evaluated": len(per_sample),
        "in_scope_overall": summarize_group(in_scope, is_oos_split=False),
        "splits": splits_summary,
    }
    return report, per_sample


# ---------------------------------------------------------------------------
# Xuất báo cáo Markdown khoa học (Base vs RAFT)
# ---------------------------------------------------------------------------
def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if val is not None else "—"


def _fmt_delta(raft_v: Optional[float], base_v: Optional[float]) -> str:
    if raft_v is None or base_v is None:
        return "—"
    d = (raft_v - base_v) * 100.0
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.2f}%"


def render_markdown_report(
    raft_report: dict[str, Any],
    base_report: Optional[dict[str, Any]],
) -> str:
    lines: list[str] = [
        "# Báo cáo Đánh giá Đa tầng Stage 8 — `Base Qwen2.5-7B-Instruct` vs `RAFT QLoRA`",
        "",
        "Đánh giá tự động bằng `src/eval/evaluate.py` trên trọn bộ **5 lát cắt đóng băng** của Dataset v2.1 (`test`, `test_real_clean`, `test_real_raw`, `test_multihop`, `test_abstention`).",
        "",
        "## 1. Bảng Tổng hợp End-to-End theo từng Lát cắt",
        "",
    ]

    if base_report:
        lines.append(
            "| Lát cắt | Mô hình | n | IRAC 3-Part | Clean (0 CJK/Loop) | Yes/No Acc (F1) | Art Full Cit | Exact Statute+Yr | Year Glitch | Numeric Fact | False Refusal (Hit) | True Abstention |"
        )
        lines.append("| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
    else:
        lines.append(
            "| Lát cắt | n | IRAC 3-Part | Clean (0 CJK/Loop) | Yes/No Acc (F1) | Art Full Cit | Exact Statute+Yr | Year Glitch | Numeric Fact | False Refusal (Hit) | True Abstention |"
        )
        lines.append("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")

    def row_cells(sp_data: dict[str, Any], is_oos: bool) -> list[str]:
        if is_oos:
            return [
                str(sp_data.get("count", 0)),
                _fmt_pct(sp_data.get("irac_compliance")),
                _fmt_pct(sp_data.get("clean_output_rate")),
                "—",
                "—",
                "—",
                _fmt_pct(sp_data.get("year_glitch_rate")),
                "—",
                "—",
                f"**{_fmt_pct(sp_data.get('true_abstention_rate'))}**",
            ]
        yn = sp_data.get("yes_no_e2e") or {}
        cit = sp_data.get("citation_e2e") or {}
        num = sp_data.get("numeric_e2e") or {}
        yn_str = (
            f"{_fmt_pct(yn.get('accuracy'))} ({_fmt_pct(yn.get('macro_f1'))})"
            if yn.get("count", 0) > 0
            else "—"
        )
        return [
            str(sp_data.get("count", 0)),
            _fmt_pct(sp_data.get("irac_compliance")),
            _fmt_pct(sp_data.get("clean_output_rate")),
            yn_str,
            _fmt_pct(cit.get("article_full_acc")),
            _fmt_pct(cit.get("exact_statute_year_acc")),
            _fmt_pct(sp_data.get("year_glitch_rate")),
            _fmt_pct(num.get("factuality")),
            _fmt_pct(sp_data.get("false_refusal_rate_on_full_hit")),
            _fmt_pct(sp_data.get("graceful_abstention_rate_on_miss")),
        ]

    for sp in ("test", "test_real_clean", "test_real_raw", "test_multihop", "test_abstention"):
        is_oos = sp == "test_abstention"
        r_sp = raft_report["splits"].get(sp)
        if not r_sp:
            continue
        if base_report and sp in base_report["splits"]:
            b_sp = base_report["splits"][sp]
            lines.append(f"| `{sp}` | Base Qwen2.5-7B | " + " | ".join(row_cells(b_sp, is_oos)) + " |")
            lines.append(f"| `{sp}` | **RAFT QLoRA** | " + " | ".join(row_cells(r_sp, is_oos)) + " |")
        else:
            lines.append(f"| `{sp}` | " + " | ".join(row_cells(r_sp, is_oos)) + " |")

    # Phần 2: Pure Generation (khi Retrieval Full-Hit = 100%)
    lines.extend(
        [
            "",
            "## 2. Đánh giá Pure Generation (Chỉ tính trên các ca `retrieval_status == full_hit`)",
            "",
            "| Lát cắt | Mô hình | Full-Hit n | Yes/No Acc (F1) | Art Full Cit | Art Partial Cit | Exact Statute+Yr | Numeric Fact | False Refusal |",
            "| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )
    for sp in ("test", "test_real_clean", "test_real_raw", "test_multihop"):
        r_sp = raft_report["splits"].get(sp)
        if not r_sp:
            continue
        pairs = []
        if base_report and sp in base_report["splits"]:
            pairs.append(("Base Qwen2.5-7B", base_report["splits"][sp]))
        pairs.append(("**RAFT QLoRA**", r_sp))
        for m_name, d in pairs:
            yn = d.get("yes_no_full_hit") or {}
            cit = d.get("citation_full_hit") or {}
            num = d.get("numeric_full_hit") or {}
            yn_str = (
                f"{_fmt_pct(yn.get('accuracy'))} ({_fmt_pct(yn.get('macro_f1'))})"
                if yn.get("count", 0) > 0
                else "—"
            )
            lines.append(
                f"| `{sp}` | {m_name} | {d.get('full_hit_count', 0)} | {yn_str} | "
                f"{_fmt_pct(cit.get('article_full_acc'))} | {_fmt_pct(cit.get('article_partial_acc'))} | "
                f"{_fmt_pct(cit.get('exact_statute_year_acc'))} | {_fmt_pct(num.get('factuality'))} | "
                f"{_fmt_pct(d.get('false_refusal_rate_on_full_hit'))} |"
            )

    # Phần 3: Tóm tắt Delta trên `test` (687) & `test_abstention` (30)
    if base_report and "test" in raft_report["splits"] and "test" in base_report["splits"]:
        rt, bt = raft_report["splits"]["test"], base_report["splits"]["test"]
        ra = raft_report["splits"].get("test_abstention", {})
        ba = base_report["splits"].get("test_abstention", {})
        lines.extend(
            [
                "",
                "## 3. Tóm tắt Chênh lệch chính (`RAFT QLoRA − Base Qwen2.5-7B`)",
                "",
                "| Chỉ số trọng tâm | Base Qwen2.5-7B | RAFT QLoRA | Delta (`RAFT − Base`) |",
                "| :--- | :-: | :-: | :-: |",
                f"| **IRAC 3-Part (`test`, n=687)** | {_fmt_pct(bt['irac_compliance'])} | {_fmt_pct(rt['irac_compliance'])} | {_fmt_delta(rt['irac_compliance'], bt['irac_compliance'])} |",
                f"| **Clean Output 0 CJK/Loop (`test`)** | {_fmt_pct(bt['clean_output_rate'])} | {_fmt_pct(rt['clean_output_rate'])} | {_fmt_delta(rt['clean_output_rate'], bt['clean_output_rate'])} |",
                f"| **Yes/No Accuracy (`test` full-hit)** | {_fmt_pct(bt['yes_no_full_hit']['accuracy'])} | {_fmt_pct(rt['yes_no_full_hit']['accuracy'])} | {_fmt_delta(rt['yes_no_full_hit']['accuracy'], bt['yes_no_full_hit']['accuracy'])} |",
                f"| **Exact Statute+Year (`test` full-hit)** | {_fmt_pct(bt['citation_full_hit']['exact_statute_year_acc'])} | {_fmt_pct(rt['citation_full_hit']['exact_statute_year_acc'])} | {_fmt_delta(rt['citation_full_hit']['exact_statute_year_acc'], bt['citation_full_hit']['exact_statute_year_acc'])} |",
                f"| **Numeric Factuality (`test` full-hit)** | {_fmt_pct(bt['numeric_full_hit']['factuality'])} | {_fmt_pct(rt['numeric_full_hit']['factuality'])} | {_fmt_delta(rt['numeric_full_hit']['factuality'], bt['numeric_full_hit']['factuality'])} |",
                f"| **True Abstention (`test_abstention`, n=30)** | {_fmt_pct(ba.get('true_abstention_rate'))} | {_fmt_pct(ra.get('true_abstention_rate'))} | {_fmt_delta(ra.get('true_abstention_rate'), ba.get('true_abstention_rate'))} |",
                f"| **False Refusal (`test` full-hit, thấp hơn = tốt hơn)** | {_fmt_pct(bt['false_refusal_rate_on_full_hit'])} | {_fmt_pct(rt['false_refusal_rate_on_full_hit'])} | {_fmt_delta(rt['false_refusal_rate_on_full_hit'], bt['false_refusal_rate_on_full_hit'])} |",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def build_error_analysis(
    raft_samples: list[dict],
    base_samples: Optional[list[dict]],
) -> list[dict]:
    """Lọc các ca lỗi của RAFT kèm câu trả lời Base để kiểm tra thủ công."""
    base_by_id = {r["eval_id"]: r for r in (base_samples or [])}
    errors: list[dict] = []
    for r in raft_samples:
        reasons: list[str] = []
        if not r["irac_ok"]:
            reasons.append("missing_irac")
        if r["has_cjk"]:
            reasons.append("cjk_chars")
        if r["has_loop"]:
            reasons.append("repetition_loop")
        if r["has_year_glitch"]:
            reasons.append("year_glitch")
        if r["split"] == "test_abstention" and not r["abstained"]:
            reasons.append("failed_abstention_oos")
        if r["retrieval_status"] == "full_hit":
            if r["abstained"]:
                reasons.append("false_refusal")
            if r["yn_gold"] is not None and r["yn_pred"] != r["yn_gold"]:
                reasons.append(f"wrong_yes_no({r['yn_pred']}!={r['yn_gold']})")
            if r["article_full_match"] is False:
                reasons.append("missing_article_citation")
            elif r["exact_statute_year_match"] is False:
                reasons.append("wrong_statute_or_year")
            if r["numeric_faithful"] is False:
                reasons.append("numeric_mismatch")

        if reasons:
            b = base_by_id.get(r["eval_id"])
            errors.append(
                {
                    "eval_id": r["eval_id"],
                    "split": r["split"],
                    "question_type": r["question_type"],
                    "retrieval_status": r["retrieval_status"],
                    "error_reasons": reasons,
                    "question": r["question"],
                    "raft_prediction": r["prediction"],
                    "base_prediction": b["prediction"] if b else "",
                    "gold_answer": r["gold_answer"],
                }
            )
    return errors


def load_preds_map(path: Path) -> dict[str, dict]:
    rows = load_jsonl(path)
    return {str(r["eval_id"]): r for r in rows if r.get("eval_id")}


def render_ablation_v3_markdown(
    base_report: Optional[dict[str, Any]],
    v21_report: Optional[dict[str, Any]],
    v3_report: dict[str, Any],
) -> str:
    """Xuất báo cáo Ablation 3 chiều (Base Qwen2.5-7B vs RAFT v2.1 vs RAFT v3.0) cho v3 Stage 4."""
    lines: list[str] = [
        "# Báo cáo Ablation Study 3 chiều (`v3 Stage 4`) — `Base` vs `RAFT v2.1` vs `RAFT v3.0`",
        "",
        "Đánh giá tự động trên toàn bộ các lát cắt `eval_inputs_v3.jsonl` bằng `src/eval/evaluate.py`.",
        "",
        "## 1. Bảng So sánh Toàn diện theo Lát cắt (End-to-End)",
        "",
        "| Lát cắt | Mô hình | n | IRAC | Clean | Yes/No Acc (F1) | Exact Statute+Yr | Numeric Fact | Broad Comp | False Refusal (Hit) | True Abstention |",
        "| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    models = []
    if base_report:
        models.append(("Base Qwen2.5-7B", base_report))
    if v21_report:
        models.append(("RAFT v2.1", v21_report))
    models.append(("**RAFT v3.0**", v3_report))

    split_order = (
        "test",
        "test_real_clean",
        "test_real_raw",
        "test_real_public_v3",
        "test_real_v3_combined",
        "test_persona_scenario",
        "test_multihop",
        "test_broad_sanction",
        "test_ood_external",
        "test_ood_unseen_article",
        "test_abstention_v3",
        "test_abstention",
    )
    for sp in split_order:
        if sp not in v3_report["splits"]:
            continue
        is_oos = sp in ("test_abstention", "test_abstention_v3")
        for m_name, rep in models:
            d = rep["splits"].get(sp)
            if not d:
                continue
            if is_oos:
                lines.append(
                    f"| `{sp}` | {m_name} | {d.get('count', 0)} | {_fmt_pct(d.get('irac_compliance'))} | "
                    f"{_fmt_pct(d.get('clean_output_rate'))} | — | — | — | — | — | **{_fmt_pct(d.get('true_abstention_rate'))}** |"
                )
            else:
                yn = d.get("yes_no_e2e") or {}
                cit = d.get("citation_e2e") or {}
                num = d.get("numeric_e2e") or {}
                yn_str = f"{_fmt_pct(yn.get('accuracy'))} ({_fmt_pct(yn.get('macro_f1'))})" if yn.get("count", 0) > 0 else "—"
                lines.append(
                    f"| `{sp}` | {m_name} | {d.get('count', 0)} | {_fmt_pct(d.get('irac_compliance'))} | "
                    f"{_fmt_pct(d.get('clean_output_rate'))} | {yn_str} | {_fmt_pct(cit.get('exact_statute_year_acc'))} | "
                    f"{_fmt_pct(num.get('factuality'))} | {_fmt_pct(d.get('broad_completeness_e2e'))} | "
                    f"{_fmt_pct(d.get('false_refusal_rate_on_full_hit'))} | {_fmt_pct(d.get('graceful_abstention_rate_on_miss'))} |"
                )

    lines.extend(["", "## 2. Tóm tắt Chênh lệch Cải thiện chính (`RAFT v3.0` vs `RAFT v2.1` & `Base`)", ""])
    lines.append("| Chỉ số trọng tâm | Base | RAFT v2.1 | RAFT v3.0 | Delta (`v3 − v2.1`) | Delta (`v3 − Base`) |")
    lines.append("| :--- | :-: | :-: | :-: | :-: | :-: |")

    def _get(rep: Optional[dict], path: list[str]) -> Optional[float]:
        cur: Any = rep
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur if isinstance(cur, (int, float)) else None

    abs_key = "test_abstention_v3" if "test_abstention_v3" in v3_report["splits"] else "test_abstention"
    real_key = "test_real_v3_combined" if "test_real_v3_combined" in v3_report["splits"] else "test_real_clean"
    kpi_rows = [
        ("Yes/No Macro-F1 (`test` full-hit)", ["splits", "test", "yes_no_full_hit", "macro_f1"]),
        ("Numeric Factuality (`test` full-hit)", ["splits", "test", "numeric_full_hit", "factuality"]),
        ("Exact Statute+Year (`test` full-hit)", ["splits", "test", "citation_full_hit", "exact_statute_year_acc"]),
        ("Broad Sanction Completeness (full-hit)", ["splits", "test_broad_sanction", "broad_completeness_full_hit"]),
        (f"False Refusal (`{real_key}` full-hit, thấp hơn tốt hơn)", ["splits", real_key, "false_refusal_rate_on_full_hit"]),
        (f"True Abstention (`{abs_key}`)", ["splits", abs_key, "true_abstention_rate"]),
        ("External OOD Exact Statute+Yr (`test_ood_external`)", ["splits", "test_ood_external", "citation_full_hit", "exact_statute_year_acc"]),
    ]
    for label, p in kpi_rows:
        vb, v21, v3 = _get(base_report, p), _get(v21_report, p), _get(v3_report, p)
        lines.append(f"| **{label}** | {_fmt_pct(vb)} | {_fmt_pct(v21)} | **{_fmt_pct(v3)}** | {_fmt_delta(v3, v21)} | {_fmt_delta(v3, vb)} |")

    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 8A / v3 Stage 4: Chấm điểm đa tầng Base vs RAFT trên CPU")
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS_PATH)
    parser.add_argument("--raft-preds", type=Path, default=DEFAULT_RAFT_PREDS, help="Dự đoán RAFT v2.1 (hoặc RAFT chính khi chạy 2-way)")
    parser.add_argument("--raft-v3-preds", type=Path, default=None, help="Dự đoán RAFT v3.0 để bật chế độ Ablation 3 chiều")
    parser.add_argument("--base-preds", type=Path, default=DEFAULT_BASE_PREDS)
    parser.add_argument("--kb-path", type=Path, default=KB_PATH)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--error-jsonl", type=Path, default=DEFAULT_ERROR_JSONL)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    args = parser.parse_args(argv)

    logger = setup_logging("stage8_evaluate")
    if not args.inputs.exists():
        raise FileNotFoundError(
            f"Khong tim thay {args.inputs}. Hay chay `python src/eval/prepare_eval_inputs.py` truoc."
        )

    eval_inputs = load_jsonl(args.inputs)
    kb_map = {str(r["chunk_id"]): r for r in load_jsonl(args.kb_path)}

    base_report = None
    base_samples = None
    if args.base_preds and args.base_preds.exists():
        base_map = load_preds_map(args.base_preds)
        logger.info("Loaded base_preds=%d", len(base_map))
        base_report, base_samples = evaluate_single_model(eval_inputs, base_map, kb_map)

    if args.raft_v3_preds and args.raft_v3_preds.exists():
        v3_map = load_preds_map(args.raft_v3_preds)
        v3_report, v3_samples = evaluate_single_model(eval_inputs, v3_map, kb_map)
        v21_report = None
        if args.raft_preds and args.raft_preds.exists():
            v21_map = load_preds_map(args.raft_preds)
            v21_report, _ = evaluate_single_model(eval_inputs, v21_map, kb_map)

        full_payload = {
            "base_qwen25": base_report,
            "raft_v21": v21_report,
            "raft_v3": v3_report,
        }
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(full_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        errors = build_error_analysis(v3_samples, base_samples)
        write_jsonl(errors, args.error_jsonl)
        md_text = render_ablation_v3_markdown(base_report, v21_report, v3_report)
    else:
        if not args.raft_preds.exists():
            raise FileNotFoundError(
                f"Khong tim thay {args.raft_preds}. Hay chay `notebooks/eval_qwen_colab.ipynb` tren Colab va giai nen vao `data/eval/`."
            )
        raft_map = load_preds_map(args.raft_preds)
        logger.info("Loaded eval_inputs=%d | raft_preds=%d", len(eval_inputs), len(raft_map))
        raft_report, raft_samples = evaluate_single_model(eval_inputs, raft_map, kb_map)
        full_payload = {
            "raft_qlora": raft_report,
            "base_qwen25": base_report,
        }
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(full_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        errors = build_error_analysis(raft_samples, base_samples)
        write_jsonl(errors, args.error_jsonl)
        md_text = render_markdown_report(raft_report, base_report)

    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(md_text, encoding="utf-8")

    logger.info("DA XUAT BAO CAO:")
    logger.info("  - JSON : %s", args.report_json)
    logger.info("  - ERR  : %s (%d ca loi)", args.error_jsonl, len(errors))
    logger.info("  - MD   : %s", args.report_md)
    print("\n" + md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
