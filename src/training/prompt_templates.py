"""
Nguồn sự thật duy nhất (Single Source of Truth) cho Prompt & Format Ngữ cảnh RAFT.

Dùng chung 100% giữa:
- Stage 7 Training (`src/training/pack_raft.py` & `notebooks/train_qwen_colab.ipynb`)
- Stage 8 Evaluation (`src/eval/evaluate.py`) & Demo Web (`app.py`)

Nhờ dùng chung 1 module duy nhất, hệ thống triệt tiêu hoàn toàn nguy cơ Prompt Skew
(lệch định dạng giữa huấn luyện và suy luận thực tế).
"""

from __future__ import annotations

import re
from typing import Optional

RAFT_SYSTEM_PROMPT: str = (
    "Bạn là trợ lý pháp lý AI chuyên về pháp luật Việt Nam. "
    "Chỉ sử dụng thông tin trong phần [Căn cứ pháp luật] được cung cấp dưới đây để trả lời "
    "chính xác câu hỏi của người dùng theo đúng bố cục 3 phần:\n"
    "**Kết luận:** (trả lời trực diện câu hỏi; với câu hỏi Có/Không bắt đầu bằng \"Có\" hoặc \"Không\")\n"
    "**Căn cứ pháp lý:** (trích dẫn chính xác Điều, Khoản, Tên văn bản và số hiệu; "
    "nếu câu hỏi cần nhiều điều luật thì trích dẫn đầy đủ các điều liên quan)\n"
    "**Giải thích:** (phân tích áp dụng ngắn gọn, trích dẫn chính xác con số phạt tiền / thời hạn tù từ văn bản gốc)\n"
    "Nếu các tài liệu trong [Căn cứ pháp luật] KHÔNG chứa đủ thông tin để trả lời, "
    "hãy trình bày rõ ràng rằng cơ sở dữ liệu hiện tại chưa có đủ căn cứ pháp lý để kết luận, "
    "tuyệt đối không tự suy diễn mức phạt tiền, khung án tù hay số điều luật."
)

# 5 biến thể câu trả lời từ chối (Abstention) chuẩn 3 phần IRAC, tránh học thuộc cứng 1 chuỗi duy nhất
ABSTENTION_ANSWERS: tuple[str, ...] = (
    (
        "**Kết luận:** Hiện tại cơ sở dữ liệu pháp luật được cung cấp chưa có đủ thông tin "
        "để kết luận chính xác câu hỏi này.\n"
        "**Căn cứ pháp lý:** Không tìm thấy điều khoản quy định trực tiếp trong các tài liệu pháp luật được cung cấp.\n"
        "**Giải thích:** Các đoạn văn bản đính kèm không đề cập trực tiếp đến tình huống hoặc chế tài bạn đang hỏi. "
        "Để tránh suy diễn sai lệch mức phạt hoặc trách nhiệm pháp lý, bạn vui lòng cung cấp thêm chi tiết "
        "tình huống hoặc tra cứu văn bản pháp luật chuyên ngành tương ứng."
    ),
    (
        "**Kết luận:** Chưa đủ căn cứ pháp lý trong các tài liệu được cung cấp để trả lời chính xác câu hỏi của bạn.\n"
        "**Căn cứ pháp lý:** Các văn bản và điều khoản đính kèm không quy định trực tiếp về vấn đề này.\n"
        "**Giải thích:** Nội dung các tài liệu hiện có không khớp trực tiếp với hành vi, thủ tục hoặc khung xử phạt "
        "được nêu trong câu hỏi. Do đó, hệ thống không thể tự suy diễn mức phạt tiền, thời hạn tù hay số điều luật áp dụng."
    ),
    (
        "**Kết luận:** Không thể kết luận chính xác do phần căn cứ pháp luật cung cấp chưa bao gồm quy định liên quan trực tiếp.\n"
        "**Căn cứ pháp lý:** Chưa có điều luật phù hợp trong danh sách tài liệu truy xuất hiện tại.\n"
        "**Giải thích:** Các điều khoản được cung cấp chỉ điều chỉnh những nội dung khác và không nêu cụ thể quy định "
        "cho trường hợp bạn hỏi. Bạn nên kiểm tra thêm các văn bản pháp luật chuyên ngành có hiệu lực hoặc hỏi ý kiến luật sư."
    ),
    (
        "**Kết luận:** Cơ sở dữ liệu pháp luật hiện tại chưa có thông tin đầy đủ để đưa ra câu trả lời chắc chắn cho tình huống này.\n"
        "**Căn cứ pháp lý:** Không có điều, khoản nào trong các tài liệu đính kèm quy định trực tiếp về câu hỏi trên.\n"
        "**Giải thích:** Vì văn bản được cung cấp không chứa quy phạm điều chỉnh trực tiếp vấn đề bạn quan tâm, "
        "hệ thống từ chối suy đoán mức xử phạt hoặc quyền, nghĩa vụ pháp lý nhằm đảm bảo tính chính xác."
    ),
    (
        "**Kết luận:** Các tài liệu pháp luật đính kèm không đủ thông tin để xác định câu trả lời chính xác.\n"
        "**Căn cứ pháp lý:** Không xác định được điều luật áp dụng trực tiếp trong phần [Căn cứ pháp luật] được cung cấp.\n"
        "**Giải thích:** Những đoạn trích dẫn hiện có không chứa căn cứ trực tiếp cho câu hỏi của người dùng. "
        "Bạn vui lòng bổ sung rõ bối cảnh vụ việc hoặc đối chiếu thêm văn bản quy phạm pháp luật liên quan."
    ),
)

# Regex dùng để đánh giá True Abstention / Over-Refusal ở Stage 7 & Stage 8
ABSTENTION_DETECT_RE = re.compile(
    r"(chưa có đủ (thông tin|căn cứ)|chưa đủ căn cứ|không đủ thông tin|"
    r"không tìm thấy điều khoản|không thể kết luận chính xác|"
    r"từ chối suy đoán|chưa có thông tin đầy đủ|không xác định được điều luật)",
    re.IGNORECASE,
)


def truncate_clean_sentence(text: str, max_chars: int) -> tuple[str, bool]:
    """
    Cắt văn bản gọn ở ranh giới câu/từ gần nhất nếu vượt `max_chars`.
    Trả về `(text_out, was_truncated)`.
    """
    clean = (text or "").strip()
    if max_chars <= 0 or len(clean) <= max_chars:
        return clean, False

    cut = clean[:max_chars]
    # Ưu tiên cắt tại dấu chấm kết thúc câu trong 25% cuối đoạn cắt
    min_boundary = int(max_chars * 0.75)
    for sep in (". ", "; ", "\n"):
        pos = cut.rfind(sep)
        if pos >= min_boundary:
            return cut[: pos + 1].strip(), True

    # Fallback: cắt tại khoảng trắng gần nhất để không xé đôi từ tiếng Việt
    sp = cut.rfind(" ")
    if sp >= min_boundary:
        return cut[:sp].strip(), True
    return cut.strip(), True


def format_single_context_block(
    doc: dict,
    rank_idx: int,
    *,
    include_penalty_metadata: bool = True,
    max_raw_chars: Optional[int] = None,
) -> tuple[str, bool]:
    """
    Định dạng 1 đoạn văn bản luật thành khối `[Tài liệu i]` gọn token, giữ 100% ngữ nghĩa pháp lý.
    Trả về `(formatted_block, was_truncated)`.
    """
    law_name = str(doc.get("law_name") or "").strip()
    article_number = str(doc.get("article_number") or "").strip()
    header_parts = [p for p in (law_name, article_number) if p]
    header_line = " | ".join(header_parts) if header_parts else str(doc.get("chunk_id") or "")

    lines = [
        f"[Tài liệu {rank_idx}]",
        f"Văn bản: {header_line}",
    ]

    if include_penalty_metadata:
        pen_parts: list[str] = []
        fine = str(doc.get("fine_range") or "").strip()
        prison = str(doc.get("prison_range") or "").strip()
        add_pen = str(doc.get("additional_penalty") or "").strip()
        if fine:
            pen_parts.append(f"Phạt tiền: {fine}")
        if prison:
            pen_parts.append(f"Phạt tù: {prison}")
        if add_pen:
            pen_parts.append(f"Hình phạt bổ sung: {add_pen}")
        if pen_parts:
            lines.append(f"Chế tài trích xuất: {' | '.join(pen_parts)}")

    raw_text = str(doc.get("raw_text") or "").strip()
    was_truncated = False
    if max_raw_chars is not None and len(raw_text) > max_raw_chars:
        raw_text, was_truncated = truncate_clean_sentence(raw_text, max_raw_chars)

    lines.append(f"Nội dung: {raw_text}")
    return "\n".join(lines), was_truncated


def build_user_prompt(
    question: str,
    context_docs: list[dict],
    *,
    include_penalty_metadata: bool = True,
    per_doc_max_chars: Optional[list[Optional[int]]] = None,
) -> tuple[str, int]:
    """
    Ghép phần `user` gồm danh sách `[Căn cứ pháp luật]` và câu hỏi người dùng.
    Trả về `(user_content, num_truncated_docs)`.
    """
    blocks: list[str] = []
    truncated_cnt = 0
    for idx, doc in enumerate(context_docs, start=1):
        cap = per_doc_max_chars[idx - 1] if (per_doc_max_chars and idx - 1 < len(per_doc_max_chars)) else None
        blk, trunc = format_single_context_block(
            doc,
            idx,
            include_penalty_metadata=include_penalty_metadata,
            max_raw_chars=cap,
        )
        blocks.append(blk)
        if trunc:
            truncated_cnt += 1

    context_section = "\n\n".join(blocks)
    user_text = (
        f"### Căn cứ pháp luật:\n"
        f"{context_section}\n\n"
        f"### Câu hỏi của người dùng:\n"
        f"{question.strip()}"
    )
    return user_text, truncated_cnt


def build_raft_messages(
    question: str,
    context_docs: list[dict],
    *,
    answer: Optional[str] = None,
    include_penalty_metadata: bool = True,
    per_doc_max_chars: Optional[list[Optional[int]]] = None,
) -> tuple[list[dict[str, str]], int]:
    """
    Tạo danh sách `messages` chuẩn ChatML cho Qwen2.5-7B-Instruct:
    - Khi training (`answer` != None): gồm `system`, `user`, `assistant`.
    - Khi inference (`answer` is None): gồm `system`, `user`.
    """
    user_text, truncated_cnt = build_user_prompt(
        question,
        context_docs,
        include_penalty_metadata=include_penalty_metadata,
        per_doc_max_chars=per_doc_max_chars,
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": RAFT_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages, truncated_cnt


def is_abstention_response(text: str) -> bool:
    """Kiểm tra nhanh câu trả lời có phải dạng từ chối (Abstention) hay không."""
    return bool(ABSTENTION_DETECT_RE.search(text or ""))
