"""
Giai đoạn 3: Trích xuất thực thể pháp lý & khung hình phạt có cấu trúc bằng Gemini API.

Đầu vào : File JSONL từ bước chunking (`luat_chunks/all_chunks.jsonl` hoặc file lẻ trong `luat_chunks/per_doc/`).
Đầu ra  : `data/structured/legal_kb.jsonl` (mỗi dòng là 1 bản ghi JSON chuẩn hóa).

Tính năng Data Engineering:
- Ép định dạng đầu ra 100% chuẩn JSON bằng Pydantic + Gemini Structured Outputs (`gemini-2.5-flash`).
- `temperature = 0.0` và System Prompt chống ảo giác (không tự suy diễn tiền phạt / án tù).
- Checkpoint / Resume theo `chunk_id`: ghi ngay sau mỗi chunk, chạy lại không tốn API cho chunk đã xong.
- Retry exponential backoff khi gặp rate-limit (HTTP 429 / 503).

Ví dụ chạy Pilot 20 chunks:
    python src/corpus/extract_schema.py --input luat_chunks/per_doc/giao_thong/Nghi_dinh_168_2024_xu_phat_giao_thong.jsonl --limit 20
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import time
from typing import Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Đường dẫn mặc định
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = BASE_DIR / "luat_chunks" / "all_chunks.jsonl"
DEFAULT_OUTPUT = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
ENV_FILE = BASE_DIR / ".env"

DEFAULT_MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
)
QUOTA_COOLDOWN_SECONDS = 300  # Khi 1 model bi 429 het quota, tam bo qua 5 phut de khong ton thoi gian retry vo ich

SYSTEM_PROMPT = """Bạn là chuyên gia kỹ thuật dữ liệu pháp lý Việt Nam.
Nhiệm vụ của bạn là đọc một hoặc nhiều đoạn văn bản quy phạm pháp luật (mỗi đoạn có `chunk_id` riêng) và trích xuất thông tin có cấu trúc CHÍNH XÁC 100% theo văn bản gốc cho TỪNG đoạn.

Quy tắc bắt buộc:
1. TUYỆT ĐỐI KHÔNG tự suy diễn, ước lượng hoặc bịa đặt số tiền phạt, thời hạn tù, mức trừ điểm hay hình phạt bổ sung không có trong văn bản.
2. Nếu đoạn văn bản chỉ là quy định chung, giải thích từ ngữ, phạm vi điều chỉnh hoặc không có chế tài xử phạt -> đặt `has_penalty = false` và để `null` cho `fine_range`, `prison_range`, `additional_penalty`.
3. Giữ nguyên đơn vị và con số chính xác trong `fine_range` và `prison_range` (ví dụ: "4.000.000 đồng đến 6.000.000 đồng", "01 năm đến 05 năm").
4. `action_summary`: Tóm tắt ngắn gọn trong 1-2 câu bằng tiếng Việt rõ ràng, dễ hiểu cho người dân.
5. `keywords`: Liệt kê 4-8 cụm từ khóa tiếng Việt ngắn gọn, ưu tiên ngôn ngữ đời thường mà người dân hay gõ khi tìm kiếm tình huống này (ví dụ: "vượt đèn đỏ", "nồng độ cồn", "không đội mũ bảo hiểm", "đi tù", "phạt tiền").
6. Khi xử lý nhiều đoạn (batch), PHẢI trả về đầy đủ đúng số lượng phần tử và giữ NGUYÊN VẸN `chunk_id` tương ứng của từng đoạn.
"""


class LegalKBExtraction(BaseModel):
    action_summary: str = Field(
        description="Tóm tắt ngắn gọn hành vi hoặc nội dung quy định chính của điều/khoản luật."
    )
    status: Literal["Cấm", "Bắt buộc", "Cho phép", "Xử phạt", "Quy định chung"] = Field(
        description="Tính chất pháp lý chính của quy định."
    )
    has_penalty: bool = Field(
        description="True nếu điều/khoản có quy định phạt tiền, phạt tù hoặc hình phạt bổ sung; ngược lại False."
    )
    fine_range: Optional[str] = Field(
        default=None,
        description="Khung tiền phạt chính xác theo văn bản gốc; null nếu không quy định phạt tiền.",
    )
    prison_range: Optional[str] = Field(
        default=None,
        description="Khung phạt tù chính xác theo văn bản gốc; null nếu không quy định phạt tù.",
    )
    additional_penalty: Optional[str] = Field(
        default=None,
        description="Hình phạt bổ sung, biện pháp khắc phục hậu quả, tước GPLX hoặc trừ điểm GPLX; null nếu không có.",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Danh sách 4-8 từ khóa đời thường tiếng Việt liên quan đến hành vi/quy định.",
    )


class LegalKBBatchItem(LegalKBExtraction):
    chunk_id: str = Field(description="Giữ nguyên chính xác chunk_id của đoạn văn bản đầu vào.")


class LegalKBBatchExtraction(BaseModel):
    items: list[LegalKBBatchItem] = Field(
        description="Danh sách kết quả trích xuất tương ứng với từng chunk_id trong batch."
    )


def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("google_genai").setLevel(logging.WARNING)
    return logging.getLogger("extract_schema")


def load_env_file(env_path: Path) -> None:
    """Nạp biến môi trường từ file .env nếu tồn tại (không cần phụ thuộc bắt buộc vào python-dotenv)."""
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


def load_completed_chunk_ids(output_path: Path) -> set[str]:
    """Đọc các chunk_id đã trích xuất thành công để hỗ trợ resume."""
    completed: set[str] = set()
    if not output_path.exists():
        return completed
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = obj.get("chunk_id")
                if cid:
                    completed.add(str(cid))
            except json.JSONDecodeError:
                continue
    return completed


def load_chunks(input_path: Path) -> list[dict]:
    chunks: list[dict] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def format_article_number(meta: dict) -> str:
    dieu = meta.get("dieu_so")
    khoan = meta.get("khoan_so")
    if dieu and khoan:
        return f"Điều {dieu}, Khoản {khoan}"
    if dieu:
        return f"Điều {dieu}"
    return "Không rõ"


def _call_gemini_structured(
    client,
    model_name: str,
    user_prompt: str,
    response_schema,
    label: str,
    *,
    fallback_models: tuple[str, ...] = FALLBACK_MODELS,
    cooldown_until: Optional[dict[str, float]] = None,
    max_retries: int = 2,
    logger: logging.Logger,
):
    from google.genai import types

    if cooldown_until is None:
        cooldown_until = {}

    all_models = [model_name, *[m for m in fallback_models if m != model_name]]
    now = time.time()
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
                        temperature=0.0,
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
                is_auth_err = any(tok in err_str for tok in ("api_key_invalid", "401", "permission_denied"))
                if is_auth_err:
                    raise

                # Nếu 429 / hết quota: đặt cooldown ngay và nhảy thẳng sang model dự phòng
                is_quota_err = any(tok in err_str for tok in ("429", "resource_exhausted", "quota"))
                if is_quota_err:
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
                        "[%s] Qua tai tam thoi (503) voi %s -> thu lai sau %ds (%d/%d)",
                        current_model,
                        label,
                        wait_s,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(wait_s)
                    continue

                if is_transient or "404" in err_str or "not_found" in err_str:
                    cooldown_until[current_model] = time.time() + 60
                    logger.warning("[%s] Khong kha dung -> chuyen sang model du phong...", current_model)
                    break
                raise

    assert last_err is not None
    raise last_err


def extract_one_chunk(
    client,
    model_name: str,
    chunk: dict,
    *,
    fallback_models: tuple[str, ...] = FALLBACK_MODELS,
    cooldown_until: Optional[dict[str, float]] = None,
    max_retries: int = 2,
    logger: logging.Logger,
) -> tuple[LegalKBExtraction, str]:
    user_prompt = (
        "Hãy trích xuất thông tin có cấu trúc từ đoạn văn bản pháp luật sau:\n\n"
        f"{chunk.get('text') or chunk.get('raw_text', '')}"
    )
    return _call_gemini_structured(
        client,
        model_name,
        user_prompt,
        LegalKBExtraction,
        label=str(chunk.get("chunk_id")),
        fallback_models=fallback_models,
        cooldown_until=cooldown_until,
        max_retries=max_retries,
        logger=logger,
    )


def extract_batch_chunks(
    client,
    model_name: str,
    batch: list[dict],
    *,
    fallback_models: tuple[str, ...] = FALLBACK_MODELS,
    cooldown_until: Optional[dict[str, float]] = None,
    max_retries: int = 2,
    logger: logging.Logger,
) -> tuple[dict[str, LegalKBExtraction], str]:
    """Gửi nhiều chunk trong 1 API call và map kết quả chính xác theo `chunk_id`."""
    blocks = []
    for item in batch:
        cid = item["chunk_id"]
        txt = item.get("text") or item.get("raw_text", "")
        blocks.append(f"=== CHUNK_ID: {cid} ===\n{txt}")

    user_prompt = (
        f"Hãy trích xuất thông tin có cấu trúc cho {len(batch)} đoạn văn bản pháp luật dưới đây. "
        "Trả về đầy đủ từng phần tử với `chunk_id` chính xác như tiêu đề mỗi đoạn:\n\n"
        + "\n\n".join(blocks)
    )
    parsed, used_model = _call_gemini_structured(
        client,
        model_name,
        user_prompt,
        LegalKBBatchExtraction,
        label=f"batch({len(batch)} chunks: {batch[0]['chunk_id']}..)",
        fallback_models=fallback_models,
        cooldown_until=cooldown_until,
        max_retries=max_retries,
        logger=logger,
    )
    mapped: dict[str, LegalKBExtraction] = {}
    for res_item in parsed.items:
        cid = res_item.chunk_id.strip()
        if cid:
            mapped[cid] = res_item
    return mapped, used_model


def build_batches(chunks: list[dict], batch_size: int, max_batch_chars: int) -> list[list[dict]]:
    """Gom chunk thành các micro-batch tôn trọng đồng thời số lượng và tổng ký tự đầu vào."""
    if batch_size <= 1:
        return [[c] for c in chunks]

    batches: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0

    for c in chunks:
        c_len = len(c.get("text") or c.get("raw_text", ""))
        if current and (len(current) >= batch_size or current_chars + c_len > max_batch_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(c)
        current_chars += c_len

    if current:
        batches.append(current)
    return batches


def build_kb_record(chunk: dict, extracted: LegalKBExtraction) -> dict:
    meta = chunk.get("metadata", {})
    ten_van_ban = meta.get("ten_van_ban", "")
    so_hieu = meta.get("so_hieu", "")
    law_name = f"{ten_van_ban} ({so_hieu})" if so_hieu else ten_van_ban

    return {
        "chunk_id": chunk["chunk_id"],
        "law_name": law_name,
        "so_hieu": so_hieu,
        "linh_vuc": meta.get("linh_vuc"),
        "phan": meta.get("phan"),
        "chuong": meta.get("chuong"),
        "muc": meta.get("muc"),
        "article_number": format_article_number(meta),
        "dieu_so": meta.get("dieu_so"),
        "khoan_so": meta.get("khoan_so"),
        "action_summary": extracted.action_summary.strip(),
        "status": extracted.status,
        "has_penalty": extracted.has_penalty,
        "fine_range": extracted.fine_range,
        "prison_range": extracted.prison_range,
        "additional_penalty": extracted.additional_penalty,
        "keywords": [kw.strip() for kw in extracted.keywords if kw and kw.strip()],
        "raw_text": chunk.get("raw_text", ""),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Giai doan 3: Trich xuat thuc the phap ly & khung hinh phat bang Gemini Structured Outputs"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="File JSONL dau vao (mac dinh: luat_chunks/all_chunks.jsonl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="File JSONL dau ra (mac dinh: data/structured/legal_kb.jsonl)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Ten model Gemini (mac dinh doc tu GEMINI_MODEL trong .env hoac {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Gioi han so chunk xu ly moi lan chay (vi du --limit 20 de chay Pilot)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=6,
        help="So chunk gom trong 1 lan goi API (mac dinh: 6; dat 1 de chay tung chunk le)",
    )
    parser.add_argument(
        "--max-batch-chars",
        type=int,
        default=12000,
        help="Gioi han tong so ky tu dau vao moi batch de giu chat luong trich xuat (mac dinh: 12000)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Thoi gian nghi giua cac request API tinh bang giay (mac dinh: 1.0)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="So lan thu lai khi gap loi mang / rate limit 429 (mac dinh: 3)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ghi de file output va chay lai tu dau (bo qua checkpoint)",
    )
    parser.add_argument("--verbose", action="store_true", help="Bat debug log")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)

    load_env_file(ENV_FILE)
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        logger.error(
            "Chua cau hinh GEMINI_API_KEY trong file .env (%s). "
            "Hay mo file .env va thay 'your_gemini_api_key_here' bang API key cua ban.",
            ENV_FILE,
        )
        return 1

    model_name = args.model or (os.environ.get("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL

    try:
        from google import genai
    except ImportError:
        logger.error("Chua cai dat thu vien `google-genai`. Hay chay: pip install google-genai pydantic")
        return 1

    input_path = args.input if args.input.is_absolute() else (BASE_DIR / args.input)
    output_path = args.output if args.output.is_absolute() else (BASE_DIR / args.output)

    if not input_path.exists():
        logger.error("Khong tim thay file dau vao: %s", input_path)
        return 1

    chunks = load_chunks(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.force and output_path.exists():
        output_path.unlink()
        completed_ids: set[str] = set()
    else:
        completed_ids = load_completed_chunk_ids(output_path)

    pending_chunks = [c for c in chunks if c.get("chunk_id") not in completed_ids]
    if args.limit is not None:
        pending_chunks = pending_chunks[: max(0, args.limit)]

    batches = build_batches(pending_chunks, max(1, args.batch_size), max(2000, args.max_batch_chars))
    logger.info(
        "Input: %s | Tong=%d | Da co checkpoint=%d | Se xu ly=%d chunks (%d batches, batch_size=%d) | Model=%s",
        input_path.name,
        len(chunks),
        len(completed_ids),
        len(pending_chunks),
        len(batches),
        args.batch_size,
        model_name,
    )

    if not pending_chunks:
        logger.info("Khong co chunk nao can xu ly them. Output: %s", output_path)
        return 0

    client = genai.Client(api_key=api_key)
    ok_count = 0
    err_count = 0
    processed_chunks = 0
    cooldown_until: dict[str, float] = {}

    try:
        with output_path.open("a", encoding="utf-8") as out_f:
            for b_idx, batch in enumerate(batches, start=1):
                missing_in_batch: list[dict] = []

                if len(batch) == 1:
                    missing_in_batch = batch
                else:
                    try:
                        mapped, used_model = extract_batch_chunks(
                            client,
                            model_name,
                            batch,
                            cooldown_until=cooldown_until,
                            max_retries=args.retries,
                            logger=logger,
                        )
                        for chunk in batch:
                            cid = chunk["chunk_id"]
                            if cid in mapped:
                                record = build_kb_record(chunk, mapped[cid])
                                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                                ok_count += 1
                                processed_chunks += 1
                                logger.info(
                                    "[%d/%d] [OK] %s (%s, batch %d/%d) | status=%s | penalty=%s | fine=%s",
                                    processed_chunks,
                                    len(pending_chunks),
                                    cid,
                                    used_model,
                                    b_idx,
                                    len(batches),
                                    record["status"],
                                    record["has_penalty"],
                                    record["fine_range"],
                                )
                            else:
                                missing_in_batch.append(chunk)
                        out_f.flush()
                        if missing_in_batch:
                            logger.warning(
                                "Batch %d/%d thieu %d chunk -> fallback goi le cho cac chunk bi sot.",
                                b_idx,
                                len(batches),
                                len(missing_in_batch),
                            )
                    except Exception as exc:
                        low_err = str(exc).lower()
                        if any(tok in low_err for tok in ("api_key_invalid", "401", "permission_denied")):
                            logger.error("Dung som do loi API key. Hay kiem tra GEMINI_API_KEY trong .env.")
                            err_count += len(batch)
                            break
                        logger.warning(
                            "Batch %d/%d loi (%s) -> fallback goi le tung chunk.",
                            b_idx,
                            len(batches),
                            str(exc).splitlines()[0][:100],
                        )
                        missing_in_batch = batch

                # Fallback gọi lẻ cho các chunk bị sót (hoặc khi batch_size=1)
                for chunk in missing_in_batch:
                    cid = chunk["chunk_id"]
                    try:
                        extracted, used_model = extract_one_chunk(
                            client,
                            model_name,
                            chunk,
                            cooldown_until=cooldown_until,
                            max_retries=args.retries,
                            logger=logger,
                        )
                        record = build_kb_record(chunk, extracted)
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out_f.flush()
                        ok_count += 1
                        processed_chunks += 1
                        logger.info(
                            "[%d/%d] [OK] %s (%s) | status=%s | penalty=%s | fine=%s",
                            processed_chunks,
                            len(pending_chunks),
                            cid,
                            used_model,
                            record["status"],
                            record["has_penalty"],
                            record["fine_range"],
                        )
                    except Exception as exc:
                        err_count += 1
                        processed_chunks += 1
                        logger.error(
                            "[%d/%d] [ERR] %s -> %s",
                            processed_chunks,
                            len(pending_chunks),
                            cid,
                            str(exc).splitlines()[0],
                        )
                        low_err = str(exc).lower()
                        if any(tok in low_err for tok in ("api_key_invalid", "401", "permission_denied")):
                            logger.error("Dung som do loi API key. Hay kiem tra GEMINI_API_KEY trong .env.")
                            return 2

                if b_idx < len(batches) and args.delay > 0:
                    time.sleep(args.delay)
    except KeyboardInterrupt:
        logger.warning("Da dung theo yeu cau nguoi dung (Ctrl+C). Tien do da duoc luu checkpoint.")

    logger.info(
        "=== HOAN TAT GIAI DOAN 3: ok=%d | err=%d | Output: %s ===",
        ok_count,
        err_count,
        output_path,
    )
    return 0 if err_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
