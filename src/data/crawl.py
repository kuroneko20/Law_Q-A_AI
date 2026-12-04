"""
Pipeline ELT thu thập và chuẩn hóa văn bản pháp luật Việt Nam -> .docx.

Kiến trúc:
- Extract (Mặc định `--source huggingface`):
    1. Tải & cache bảng `metadata` (~14 MB Parquet) từ `th1nhng0/vietnamese-legal-documents`
       vào `luat_raw_downloads/_hf_metadata.parquet` để đối chiếu chính xác `id` theo `so_ky_hieu`
       (tránh lỗi sai `ItemID` hardcode và tránh gọi API vô ích cho văn bản không tồn tại).
    2. Chỉ tải `content_html` cho các `id` hợp lệ qua Hugging Face Datasets Server API
       (`datasets-server.huggingface.co/filter`) với `ThreadPoolExecutor` (song song).
    3. Lưu HTML thô vào `luat_raw_downloads/<linh_vuc>/<ten_file>.html`.
  Hỗ trợ thêm `--source local` (chỉ chuyển đổi file trong `luat_raw_downloads`) và `--source vbpl`.
- Transform : Parse HTML bằng BeautifulSoup -> chuẩn hóa nội dung -> xuất `.docx` vào `luat_clean_docx/`.
              Nếu đã có file `.docx` gốc trong `luat_raw_downloads/`, copy thẳng để giữ định dạng gốc.
- Load/Pack : Ghi báo cáo chi tiết `crawl_report.json` và nén `bo_luat_vn_docx.zip`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Iterable, Optional

from bs4 import BeautifulSoup
from docx import Document
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Cấu hình mặc định
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "luat_raw_downloads"
OUT_DIR = BASE_DIR / "luat_clean_docx"
REPORT_PATH = BASE_DIR / "crawl_report.json"
ZIP_BASE = BASE_DIR / "bo_luat_vn_docx"
HF_META_CACHE = RAW_DIR / "_hf_metadata.parquet"

HF_PARQUET_API = "https://datasets-server.huggingface.co/parquet"
HF_FILTER_API = "https://datasets-server.huggingface.co/filter"
HF_DATASET = "th1nhng0/vietnamese-legal-documents"
VBPL_FULLTEXT_URL = "https://vbpl.vn/TW/Pages/vbpq-toanvan.aspx?ItemID={item_id}"

CONTENT_SELECTORS = (
    "#toanvancontent",
    "#divToanVan",
    ".fulltext",
    ".toanvancontent",
    "div.content-detail",
)

FOOTER_KEYWORDS = (
    "in văn bản",
    "văn bản liên quan",
    "lược đồ văn bản",
    "tải về bản word",
    "bản quyền thuộc về bộ tư pháp",
)

MIN_VALID_LINES = 25


@dataclass(frozen=True)
class LegalDocument:
    linh_vuc: str
    so_hieu: str
    ten_file: str
    item_id: Optional[str] = None

    @property
    def title(self) -> str:
        return self.ten_file.replace("_", " ")


@dataclass
class ProcessResult:
    linh_vuc: str
    so_hieu: str
    ten_file: str
    item_id: Optional[str]
    url: Optional[str]
    status: str  # ok | skipped | not_found | blocked_waf | http_error | parse_error | error
    http_status: Optional[int] = None
    source_type: Optional[str] = None  # local_docx | local_html | hf_dataset | web_html
    raw_path: Optional[str] = None
    output_path: Optional[str] = None
    output_size_kb: Optional[int] = None
    message: str = ""


# Danh mục văn bản cần thu thập (business key chính là `so_hieu`; `item_id` sẽ được đối chiếu lại từ metadata)
VAN_BAN_LIST: list[LegalDocument] = [
    LegalDocument("hinh_su_dan_su", "91/2015/QH13", "Bo_luat_Dan_su_2015", "95942"),
    LegalDocument("hinh_su_dan_su", "100/2015/QH13", "Bo_luat_Hinh_su_2015", "96122"),
    LegalDocument("hinh_su_dan_su", "101/2015/QH13", "Bo_luat_To_tung_hinh_su_2015", None),
    LegalDocument("hinh_su_dan_su", "36/2026/QH16", "Bo_luat_Hinh_su_2026", None),
    LegalDocument("hinh_su_dan_su", "50/2026/QH16", "Bo_luat_To_tung_hinh_su_2026", None),
    LegalDocument("giao_thong", "36/2024/QH15", "Luat_Trat_tu_ATGT_duong_bo_2024", "168536"),
    LegalDocument("giao_thong", "35/2024/QH15", "Luat_Duong_bo_2024", "168535"),
    LegalDocument("giao_thong", "168/2024/NĐ-CP", "Nghi_dinh_168_2024_xu_phat_giao_thong", None),
    LegalDocument("kinh_te", "31/2024/QH15", "Luat_Dat_dai_2024", "165352"),
    LegalDocument("kinh_te", "59/2020/QH14", "Luat_Doanh_nghiep_2020", "143062"),
    LegalDocument("kinh_te", "36/2005/QH11", "Luat_Thuong_mai_2005", "18133"),
    LegalDocument("kinh_te", "143/2025/QH15", "Luat_Dau_tu_2025", None),
    LegalDocument("y_te", "15/2023/QH15", "Luat_Kham_benh_chua_benh_2023", "159315"),
    LegalDocument("y_te", "51/2024/QH15", "Luat_Bao_hiem_y_te_sua_doi_2024", None),
    LegalDocument("y_te", "114/2025/QH15", "Luat_Phong_benh_2025", None),
    LegalDocument("y_te", "165/2026/NĐ-CP", "Nghi_dinh_165_2026_huong_dan_Luat_Phong_benh", None),
]


def setup_logging(verbose: bool = False) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("vbpl_pipeline")


# ---------------------------------------------------------------------------
# Tầng Extract 1: Hugging Face Metadata Parquet (local cache) + Content API
# ---------------------------------------------------------------------------
def ensure_hf_metadata(
    force_refresh: bool,
    timeout_s: int,
    logger: logging.Logger,
) -> dict[str, list[dict]]:
    """
    Tải (1 lần) file metadata Parquet (~14 MB) và lập chỉ mục danh sách candidate theo `so_ky_hieu`.
    Ưu tiên bản tiếng Việt (không có tiền tố `vbpqta_`) và phạm vi Trung ương / Toàn quốc.
    """
    if not HF_META_CACHE.exists() or HF_META_CACHE.stat().st_size == 0 or force_refresh:
        logger.info("Dang tai metadata Parquet cua %s (chi tai 1 lan)...", HF_DATASET)
        resp = requests.get(HF_PARQUET_API, params={"dataset": HF_DATASET}, timeout=timeout_s)
        resp.raise_for_status()
        parquet_files = resp.json().get("parquet_files", [])
        meta_url = next(
            (f["url"] for f in parquet_files if f.get("config") == "metadata" and f.get("split") == "data"),
            None,
        )
        if not meta_url:
            raise RuntimeError(f"Khong tim thay file parquet metadata/data tren {HF_DATASET}")

        HF_META_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = HF_META_CACHE.with_suffix(".parquet.tmp")
        with requests.get(meta_url, stream=True, timeout=timeout_s) as dl:
            dl.raise_for_status()
            with tmp_path.open("wb") as f:
                for chunk in dl.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        tmp_path.replace(HF_META_CACHE)
        logger.info("Da cache metadata: %s (%.1f MB)", HF_META_CACHE, HF_META_CACHE.stat().st_size / 1048576)

    df = pd.read_parquet(HF_META_CACHE, columns=["id", "so_ky_hieu", "title", "pham_vi", "loai_van_ban"])
    df = df.dropna(subset=["id", "so_ky_hieu"])
    df["id_str"] = df["id"].astype(str).str.strip()
    df["key"] = df["so_ky_hieu"].astype(str).str.strip().str.upper()

    # Ưu tiên: bản tiếng Việt (không phải vbpqta_), sau đó tới Trung ương / Toàn quốc
    df["is_vi"] = (~df["id_str"].str.lower().str.startswith("vbpqta_")).astype(int)
    df["is_national"] = df["pham_vi"].astype(str).isin(["Trung ương", "Toàn quốc"]).astype(int)
    df = df.sort_values(by=["is_vi", "is_national"], ascending=[False, False])

    index: dict[str, list[dict]] = {}
    for row in df.itertuples(index=False):
        entry = {
            "id": row.id_str,
            "so_ky_hieu": str(row.so_ky_hieu),
            "title": str(row.title or ""),
            "pham_vi": str(row.pham_vi or ""),
        }
        index.setdefault(row.key, []).append(entry)
    logger.info("Da nap %d so ky hieu vao chi muc metadata local.", len(index))
    return index


def fetch_hf_content_by_id(
    item_id: str,
    timeout_s: int = 60,
    retries: int = 2,
) -> tuple[Optional[int], Optional[str], Optional[str]]:
    """Tải `content_html` từ config `content` theo `id` đã được xác thực từ metadata."""
    safe_id = item_id.replace("'", "''")
    params = {
        "dataset": HF_DATASET,
        "config": "content",
        "split": "data",
        "where": f'"id"=\'{safe_id}\'',
        "length": 1,
    }
    last_status: Optional[int] = None
    last_err: Optional[str] = None

    for attempt in range(retries + 1):
        try:
            resp = requests.get(
                HF_FILTER_API,
                params=params,
                headers={"User-Agent": "vbpl-elt-pipeline/1.0"},
                timeout=timeout_s,
            )
            last_status = resp.status_code
            if resp.status_code == 200:
                rows = resp.json().get("rows", [])
                if not rows:
                    return 200, None, f"Khong co ban ghi content cho id={item_id}"
                html = rows[0]["row"].get("content_html") or ""
                if html.strip():
                    return 200, html, None
                return 200, None, f"content_html rong cho id={item_id}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            return resp.status_code, None, f"HF API HTTP {resp.status_code}: {resp.text[:160]}"
        except requests.RequestException as exc:
            last_err = f"HF API loi mang: {exc}"
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue

    return last_status, None, last_err


# ---------------------------------------------------------------------------
# Tầng Extract 2: Playwright trực tiếp từ vbpl.vn (tùy chọn --source vbpl)
# ---------------------------------------------------------------------------
def is_waf_block_page(http_status: Optional[int], text_snippet: str) -> bool:
    low = text_snippet.lower()
    if http_status == 403:
        return True
    block_markers = (
        "sorry, you have been blocked",
        "you are unable to access",
        "access denied",
        "attention required",
    )
    return any(marker in low for marker in block_markers)


def fetch_html_from_vbpl(
    context,
    url: str,
    timeout_ms: int = 25000,
) -> tuple[Optional[int], Optional[str], Optional[str]]:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    page = context.new_page()
    try:
        response = page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
        http_status = response.status if response else None
        page.wait_for_timeout(1500)

        body_preview = ""
        try:
            body_preview = page.locator("body").inner_text(timeout=3000)[:500]
        except Exception:
            pass

        if is_waf_block_page(http_status, body_preview):
            return (
                http_status,
                None,
                f"Bi WAF chan (HTTP {http_status}): {body_preview.splitlines()[0] if body_preview else 'Access blocked'}",
            )

        if http_status is not None and http_status >= 400:
            return http_status, None, f"HTTP error {http_status}"

        best_html = page.content()
        for frame in page.frames:
            try:
                frame_html = frame.content()
                if len(frame_html) > len(best_html):
                    best_html = frame_html
            except Exception:
                continue

        return http_status, best_html, None
    except PlaywrightTimeoutError:
        return None, None, f"Timeout sau {timeout_ms}ms khi tai {url}"
    except Exception as exc:
        return None, None, f"Loi Playwright: {str(exc).splitlines()[0]}"
    finally:
        page.close()


# ---------------------------------------------------------------------------
# Tầng Transform: Parse HTML & làm sạch văn bản -> .docx
# ---------------------------------------------------------------------------
def extract_text_from_html(html: str) -> str:
    """Trích xuất text sạch từ HTML, ưu tiên đúng DOM container toàn văn của vbpl.vn."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside"]):
        tag.decompose()

    for selector in CONTENT_SELECTORS:
        container = soup.select_one(selector)
        if container:
            text = container.get_text(separator="\n", strip=True)
            if len(text.splitlines()) >= MIN_VALID_LINES:
                return text

    body = soup.body or soup
    return body.get_text(separator="\n", strip=True)


def clean_text_lines(raw_text: str) -> list[str]:
    """Chuẩn hóa dòng, cắt header/footer an toàn mà không làm cụt nội dung điều luật."""
    lines = [" ".join(line.split()) for line in raw_text.splitlines()]
    lines = [line for line in lines if len(line) > 1]

    if not lines:
        return []

    # 1. Tìm điểm bắt đầu văn bản (ưu tiên Quốc hiệu, sau đó tới tên loại văn bản)
    start_idx = 0
    for i, line in enumerate(lines):
        if "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM" in line.upper():
            start_idx = i
            break
    else:
        for i, line in enumerate(lines):
            up = line.upper()
            if up.startswith(("BỘ LUẬT", "LUẬT ", "NGHỊ ĐỊNH")):
                start_idx = i
                break

    # 2. Cắt chân trang điều hướng: chỉ quét xuôi trong tối đa 30 dòng cuối và dừng ngay khi gặp dòng footer đầu tiên
    end_idx = len(lines)
    tail_floor = max(start_idx + MIN_VALID_LINES, len(lines) - 30)
    for i in range(tail_floor, len(lines)):
        low = lines[i].lower()
        if any(kw in low for kw in FOOTER_KEYWORDS):
            end_idx = i
            break

    return lines[start_idx:end_idx] if end_idx > start_idx else lines[start_idx:]


def save_clean_docx(clean_lines: list[str], save_path: Path, title: str, so_hieu: str) -> bool:
    if len(clean_lines) < MIN_VALID_LINES:
        return False

    save_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading(f"{title} ({so_hieu})", level=1)
    for line in clean_lines:
        doc.add_paragraph(line)
    doc.save(str(save_path))
    return True


# ---------------------------------------------------------------------------
# Orchestrator: Extract -> Transform -> Load
# ---------------------------------------------------------------------------
def process_document(
    item: LegalDocument,
    *,
    source: str,
    meta_index: Optional[dict[str, list[dict]]],
    browser_context,
    force: bool,
    timeout_s: int,
    logger: logging.Logger,
) -> ProcessResult:
    raw_lv_dir = RAW_DIR / item.linh_vuc
    out_lv_dir = OUT_DIR / item.linh_vuc
    raw_lv_dir.mkdir(parents=True, exist_ok=True)
    out_lv_dir.mkdir(parents=True, exist_ok=True)

    raw_docx = raw_lv_dir / f"{item.ten_file}.docx"
    raw_html = raw_lv_dir / f"{item.ten_file}.html"
    final_docx = out_lv_dir / f"{item.ten_file}.docx"

    # Danh sách candidate ID theo thứ tự ưu tiên từ metadata (+ fallback item.item_id nếu có)
    meta_candidates = list(meta_index.get(item.so_hieu.strip().upper(), [])) if meta_index is not None else []
    candidate_ids: list[str] = [c["id"] for c in meta_candidates]
    if item.item_id and item.item_id not in candidate_ids:
        candidate_ids.append(item.item_id)

    resolved_id = candidate_ids[0] if candidate_ids else item.item_id
    target_url = VBPL_FULLTEXT_URL.format(item_id=resolved_id) if resolved_id else None

    # 1. Idempotency: bỏ qua nếu output đã tồn tại và không bật --force
    if final_docx.exists() and final_docx.stat().st_size > 0 and not force:
        size_kb = final_docx.stat().st_size // 1024
        logger.info("[SKIP] [%s] %s -> Da ton tai (%d KB)", item.linh_vuc, item.so_hieu, size_kb)
        return ProcessResult(
            linh_vuc=item.linh_vuc,
            so_hieu=item.so_hieu,
            ten_file=item.ten_file,
            item_id=resolved_id,
            url=target_url,
            status="skipped",
            output_path=str(final_docx),
            output_size_kb=size_kb,
            message="Output da ton tai, bo qua (dung --force de chay lai)",
        )

    # 2. Nếu có sẵn file .docx gốc trong luat_raw_downloads -> copy thẳng
    if raw_docx.exists() and raw_docx.stat().st_size > 0:
        shutil.copy2(raw_docx, final_docx)
        size_kb = final_docx.stat().st_size // 1024
        logger.info("[OK-DOCX] [%s] %s -> Copy tu file goc (%d KB)", item.linh_vuc, item.so_hieu, size_kb)
        return ProcessResult(
            linh_vuc=item.linh_vuc,
            so_hieu=item.so_hieu,
            ten_file=item.ten_file,
            item_id=resolved_id,
            url=target_url,
            status="ok",
            source_type="local_docx",
            raw_path=str(raw_docx),
            output_path=str(final_docx),
            output_size_kb=size_kb,
            message="Copy tu file .docx goc trong luat_raw_downloads",
        )

    # 3. Extract
    html_content: Optional[str] = None
    http_status: Optional[int] = None
    source_type: Optional[str] = None

    if raw_html.exists() and raw_html.stat().st_size > 0 and not force:
        html_content = raw_html.read_text(encoding="utf-8", errors="ignore")
        source_type = "local_html"
    elif source == "local":
        logger.warning("[MISS-RAW] [%s] %s -> Chua co file raw trong %s", item.linh_vuc, item.so_hieu, raw_lv_dir)
        return ProcessResult(
            linh_vuc=item.linh_vuc,
            so_hieu=item.so_hieu,
            ten_file=item.ten_file,
            item_id=resolved_id,
            url=target_url,
            status="skipped",
            message="Che do local: chua co file .html/.docx trong luat_raw_downloads",
        )
    elif source == "huggingface":
        if not candidate_ids:
            logger.warning(
                "[NOT-FOUND] [%s] %s -> Khong co trong metadata cua %s",
                item.linh_vuc,
                item.so_hieu,
                HF_DATASET,
            )
            return ProcessResult(
                linh_vuc=item.linh_vuc,
                so_hieu=item.so_hieu,
                ten_file=item.ten_file,
                item_id=None,
                url=None,
                status="not_found",
                message=f"Khong tim thay so_ky_hieu='{item.so_hieu}' trong metadata {HF_DATASET}",
            )

        last_err: Optional[str] = None
        for cand_id in candidate_ids:
            http_status, cand_html, err = fetch_hf_content_by_id(cand_id, timeout_s=timeout_s)
            if err or not cand_html:
                last_err = err
                continue
            # Kiểm tra chất lượng nội dung ngay: tránh chọn bản HTML rỗng/placeholder
            cand_lines = clean_text_lines(extract_text_from_html(cand_html))
            if len(cand_lines) >= MIN_VALID_LINES:
                resolved_id = cand_id
                target_url = VBPL_FULLTEXT_URL.format(item_id=resolved_id)
                html_content = cand_html
                break
            last_err = f"id={cand_id} co HTML rong/ngan ({len(cand_lines)} dong)"

        if not html_content:
            logger.warning("[NOT-FOUND] [%s] %s (tried=%s) -> %s", item.linh_vuc, item.so_hieu, candidate_ids, last_err)
            return ProcessResult(
                linh_vuc=item.linh_vuc,
                so_hieu=item.so_hieu,
                ten_file=item.ten_file,
                item_id=resolved_id,
                url=target_url,
                status="not_found",
                http_status=http_status,
                message=last_err or "Khong co content_html hop le tren Hugging Face dataset",
            )
        raw_html.write_text(html_content, encoding="utf-8")
        source_type = "hf_dataset"
    elif source == "vbpl":
        if not target_url:
            logger.warning("[NO-ID] [%s] %s -> Thieu ItemID de mo truc tiep vbpl.vn", item.linh_vuc, item.so_hieu)
            return ProcessResult(
                linh_vuc=item.linh_vuc,
                so_hieu=item.so_hieu,
                ten_file=item.ten_file,
                item_id=None,
                url=None,
                status="not_found",
                message="Chua co ItemID trong VAN_BAN_LIST",
            )
        http_status, html_content, err = fetch_html_from_vbpl(browser_context, target_url, timeout_ms=timeout_s * 1000)
        if err or not html_content:
            status = "blocked_waf" if http_status == 403 or (err and "WAF" in err) else "http_error"
            logger.error("[%s] [%s] %s -> %s", status.upper(), item.linh_vuc, item.so_hieu, err)
            return ProcessResult(
                linh_vuc=item.linh_vuc,
                so_hieu=item.so_hieu,
                ten_file=item.ten_file,
                item_id=resolved_id,
                url=target_url,
                status=status,
                http_status=http_status,
                message=err or "Khong nhan duoc HTML",
            )
        raw_html.write_text(html_content, encoding="utf-8")
        source_type = "web_html"

    # 4. Transform: HTML -> clean lines -> .docx
    raw_text = extract_text_from_html(html_content or "")
    clean_lines = clean_text_lines(raw_text)

    if save_clean_docx(clean_lines, final_docx, item.title, item.so_hieu):
        size_kb = final_docx.stat().st_size // 1024
        logger.info(
            "[OK] [%s] %s (id=%s) -> Thanh cong (%d dong, %d KB, nguon=%s)",
            item.linh_vuc,
            item.so_hieu,
            resolved_id,
            len(clean_lines),
            size_kb,
            source_type,
        )
        return ProcessResult(
            linh_vuc=item.linh_vuc,
            so_hieu=item.so_hieu,
            ten_file=item.ten_file,
            item_id=resolved_id,
            url=target_url,
            status="ok",
            http_status=http_status,
            source_type=source_type,
            raw_path=str(raw_html),
            output_path=str(final_docx),
            output_size_kb=size_kb,
            message=f"Trich xuat thanh cong {len(clean_lines)} dong",
        )

    logger.warning(
        "[PARSE-FAIL] [%s] %s -> Chi thu duoc %d dong (< %d). Kiem tra raw HTML: %s",
        item.linh_vuc,
        item.so_hieu,
        len(clean_lines),
        MIN_VALID_LINES,
        raw_html,
    )
    return ProcessResult(
        linh_vuc=item.linh_vuc,
        so_hieu=item.so_hieu,
        ten_file=item.ten_file,
        item_id=resolved_id,
        url=target_url,
        status="parse_error",
        http_status=http_status,
        source_type=source_type,
        raw_path=str(raw_html),
        message=f"Noi dung sau khi lam sach qua ngan ({len(clean_lines)} dong)",
    )


def write_report(results: Iterable[ProcessResult], report_path: Path) -> None:
    rows = [asdict(r) for r in results]
    summary: dict[str, int] = {}
    for row in rows:
        summary[row["status"]] = summary.get(row["status"], 0) + 1

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(rows),
        "summary": summary,
        "items": rows,
    }
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ELT pipeline thu thap va chuan hoa van ban luat (.docx)")
    parser.add_argument(
        "--source",
        choices=("huggingface", "local", "vbpl"),
        default="huggingface",
        help="Nguon lay du lieu: huggingface (mac dinh), local (chi transform file co san), vbpl (Playwright)",
    )
    parser.add_argument("--transform-only", action="store_true", help="Tuong duong --source local")
    parser.add_argument("--force", action="store_true", help="Chay lai va ghi de cac file da ton tai")
    parser.add_argument("--refresh-meta", action="store_true", help="Tai lai bang metadata Parquet tu Hugging Face")
    parser.add_argument("--workers", type=int, default=4, help="So luong tai song song cho nguon huggingface")
    parser.add_argument("--delay", type=float, default=1.5, help="Thoi gian nghi giua cac request vbpl (giay)")
    parser.add_argument("--timeout", type=int, default=60, help="Timeout moi request tinh bang giay")
    parser.add_argument("--no-zip", action="store_true", help="Khong tao file nen .zip cuoi cung")
    parser.add_argument("--verbose", action="store_true", help="Bat debug log")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)
    source = "local" if args.transform_only else args.source

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Bat dau pipeline | source=%s | total=%d van ban", source, len(VAN_BAN_LIST))
    results: list[ProcessResult] = []

    if source == "huggingface":
        meta_index = ensure_hf_metadata(force_refresh=args.refresh_meta, timeout_s=args.timeout, logger=logger)
        workers = max(1, min(args.workers, len(VAN_BAN_LIST)))
        result_by_idx: dict[int, ProcessResult] = {}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    process_document,
                    item,
                    source="huggingface",
                    meta_index=meta_index,
                    browser_context=None,
                    force=args.force,
                    timeout_s=args.timeout,
                    logger=logger,
                ): idx
                for idx, item in enumerate(VAN_BAN_LIST)
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                result_by_idx[idx] = fut.result()

        results = [result_by_idx[i] for i in range(len(VAN_BAN_LIST))]

    elif source == "local":
        for item in VAN_BAN_LIST:
            results.append(
                process_document(
                    item,
                    source="local",
                    meta_index=None,
                    browser_context=None,
                    force=args.force,
                    timeout_s=args.timeout,
                    logger=logger,
                )
            )

    elif source == "vbpl":
        from playwright.sync_api import sync_playwright

        consecutive_waf_blocks = 0
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(ignore_https_errors=True)
            try:
                for idx, item in enumerate(VAN_BAN_LIST):
                    if consecutive_waf_blocks >= 2 and item.item_id:
                        logger.error("[CIRCUIT-OPEN] Dung goi vbpl.vn vi WAF chan lien tiep.")
                        results.append(
                            ProcessResult(
                                linh_vuc=item.linh_vuc,
                                so_hieu=item.so_hieu,
                                ten_file=item.ten_file,
                                item_id=item.item_id,
                                url=VBPL_FULLTEXT_URL.format(item_id=item.item_id),
                                status="blocked_waf",
                                message="Dung som do circuit breaker (WAF chan lien tiep)",
                            )
                        )
                        continue

                    res = process_document(
                        item,
                        source="vbpl",
                        meta_index=None,
                        browser_context=context,
                        force=args.force,
                        timeout_s=args.timeout,
                        logger=logger,
                    )
                    results.append(res)
                    if res.status == "blocked_waf":
                        consecutive_waf_blocks += 1
                    elif res.source_type == "web_html":
                        consecutive_waf_blocks = 0

                    if res.source_type == "web_html" and idx < len(VAN_BAN_LIST) - 1 and args.delay > 0:
                        time.sleep(args.delay)
            finally:
                browser.close()

    write_report(results, REPORT_PATH)

    ok_count = sum(1 for r in results if r.status in ("ok", "skipped") and r.output_path)
    if not args.no_zip and ok_count > 0:
        zip_file = shutil.make_archive(str(ZIP_BASE), "zip", str(OUT_DIR))
        logger.info("Da dong goi file nen: %s", zip_file)
    elif not args.no_zip:
        logger.info("Bo qua dong goi .zip vi chua co van ban nao thanh cong.")

    logger.info(
        "=== HOAN TAT: %d/%d van ban san sang | Bao cao chi tiet: %s ===",
        ok_count,
        len(VAN_BAN_LIST),
        REPORT_PATH,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
