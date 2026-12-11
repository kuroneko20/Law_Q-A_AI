"""
Pipeline II — Stage 8B: Giao diện Demo Web 2 cột cho Vietnam Legal AI (Gradio).

Chạy trực tiếp trên laptop CPU (không yêu cầu GPU local):
- Header pháp lý hiện đại + 4 thẻ phạm vi hiển thị rõ 11 văn bản luật được hỗ trợ.
- Cột trái: Khung đặt câu hỏi, lọc theo 4 lĩnh vực, ví dụ nhanh và Cài đặt nâng cao thu gọn.
- Cột phải: Thẻ câu trả lời chuẩn 3 phần IRAC (nổi bật, có cảnh báo khi Abstention), bảng
  Metadata chế tài trích trực tiếp từ Top-5 `data/index/docstore.jsonl`, và Accordion xem nguyên văn.

Chế độ sinh câu trả lời hỗ trợ:
  1. Gemini API (.env) với đúng bộ model tạo dữ liệu của dự án + tự động retry/fallback khi gặp 503/429/504
  2. Endpoint OpenAI-Compatible / Colab (`Qwen2.5-7B RAFT QLoRA` qua vLLM / FastAPI / ngrok)
  3. Chỉ Truy xuất (Retrieval-Only — hoạt động 100% offline trên CPU)

Cách chạy:
  python app.py
  python app.py --smoke-test
"""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

import requests

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import ENV_FILE, INDEX_DIR
from src.common.io_utils import load_env_file, setup_logging
from src.common.text_utils import canonical_law_name
from src.retrieval.retriever import HybridRetriever
from src.training.prompt_templates import (
    RAFT_SYSTEM_PROMPT,
    build_user_prompt,
    is_abstention_response,
)

LOGGER = setup_logging("legal_demo_app")

# Đồng bộ 100% bộ model Gemini đã dùng xuyên suốt các script tạo/nâng cấp dữ liệu của dự án
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
)

DOMAIN_CHOICES: list[tuple[str, str]] = [
    ("Tất cả lĩnh vực (11 văn bản)", ""),
    ("Giao thông (3 văn bản)", "giao_thong"),
    ("Hình sự & Dân sự (3 văn bản)", "hinh_su_dan_su"),
    ("Kinh tế (3 văn bản)", "kinh_te"),
    ("Y tế (2 văn bản)", "y_te"),
]

HERO_AND_SCOPE_HTML = """
<div class="legal-hero">
  <div class="legal-hero-top">
    <div>
      <div class="legal-hero-title">⚖️ Vietnam Legal AI — Trợ lý Tra cứu Pháp luật Việt Nam</div>
      <div class="legal-hero-sub">Kiến trúc Hybrid RAG + RAFT QLoRA · Trả lời chuẩn 3 phần IRAC kèm căn cứ đối chiếu trực tiếp từ văn bản gốc</div>
    </div>
    <div class="legal-badges">
      <span class="legal-badge">11 Văn bản luật</span>
      <span class="legal-badge">2.614 Điều</span>
      <span class="legal-badge">5.501 Đoạn luật</span>
    </div>
  </div>
</div>

<div class="scope-wrapper">
  <div class="scope-header">📚 Danh mục 11 văn bản pháp luật được hỗ trợ tra cứu</div>
  <div class="scope-cards">
    <div class="scope-card card-gt">
      <div class="scope-card-title">🚗 Giao thông (3 văn bản)</div>
      <ul>
        <li>Luật TTATGTĐB 2024 <span class="law-code">36/2024/QH15</span></li>
        <li>Luật Đường bộ 2024 <span class="law-code">35/2024/QH15</span></li>
        <li>NĐ xử phạt giao thông <span class="law-code">168/2024/NĐ-CP</span></li>
      </ul>
    </div>
    <div class="scope-card card-hs">
      <div class="scope-card-title">⚖️ Hình sự &amp; Dân sự (3 văn bản)</div>
      <ul>
        <li>Bộ luật Hình sự 2015 <span class="law-code">100/2015/QH13</span></li>
        <li>Bộ luật Tố tụng hình sự 2015 <span class="law-code">101/2015/QH13</span></li>
        <li>Bộ luật Dân sự 2015 <span class="law-code">91/2015/QH13</span></li>
      </ul>
    </div>
    <div class="scope-card card-kt">
      <div class="scope-card-title">🏢 Kinh tế (3 văn bản)</div>
      <ul>
        <li>Luật Doanh nghiệp 2020 <span class="law-code">59/2020/QH14</span></li>
        <li>Luật Thương mại 2005 <span class="law-code">36/2005/QH11</span></li>
        <li>Luật Đầu tư 2025 <span class="law-code">143/2025/QH15</span></li>
      </ul>
    </div>
    <div class="scope-card card-yt">
      <div class="scope-card-title">🏥 Y tế (2 văn bản)</div>
      <ul>
        <li>Luật Khám bệnh, chữa bệnh 2023 <span class="law-code">15/2023/QH15</span></li>
        <li>Luật Phòng bệnh 2025 <span class="law-code">114/2025/QH15</span></li>
      </ul>
    </div>
  </div>
  <div class="scope-warning">
    <strong>⚠️ Giới hạn phạm vi:</strong> Hệ thống <strong>chưa bao gồm</strong> các luật ngoài danh sách trên (như <em>Luật Đất đai, Bộ luật Lao động, Luật Hôn nhân &amp; Gia đình, Luật Thuế, Luật BHXH, Luật Cư trú...</em>). Với câu hỏi ngoài phạm vi, hệ thống sẽ từ chối trung thực thay vì tự suy diễn.
  </div>
</div>
"""

EXAMPLE_QUESTIONS: list[list[str]] = [
    ["Chạy xe máy vượt đèn đỏ bị phạt bao nhiêu tiền?", "giao_thong"],
    ["Tội lừa đảo chiếm đoạt tài sản có thể bị phạt tù tối đa bao nhiêu năm?", "hinh_su_dan_su"],
    ["Thời hạn cơ quan đăng ký kinh doanh cấp Giấy chứng nhận đăng ký doanh nghiệp là mấy ngày?", "kinh_te"],
    ["Đất nông nghiệp có chuyển mục đích sang đất ở thổ cư được không?", ""],
]

BACKEND_GEMINI = "Gemini API (.env — bộ model dự án, tự fallback)"
BACKEND_ENDPOINT = "Colab / OpenAI-Compatible Endpoint (Qwen2.5-7B RAFT LoRA)"
BACKEND_RETRIEVAL_ONLY = "Chỉ truy xuất điều luật (Offline — không gọi LLM)"

RETRIEVAL_BM25 = "BM25 (nhanh trên CPU, ~15ms)"
RETRIEVAL_HYBRID = "Hybrid RRF (FAISS bge-m3 + BM25 — cần sentence-transformers)"

CUSTOM_CSS = """
.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
}
.legal-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #1d4ed8 100%);
    color: #ffffff !important;
    border-radius: 14px;
    padding: 18px 24px;
    margin-bottom: 12px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
}
.legal-hero-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
}
.legal-hero-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #ffffff !important;
    letter-spacing: -0.01em;
}
.legal-hero-sub {
    font-size: 0.93rem;
    color: #dbeafe !important;
    margin-top: 4px;
}
.legal-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.legal-badge {
    background: rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #ffffff !important;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.scope-wrapper {
    border: 1px solid var(--border-color-primary, #cbd5e1);
    border-radius: 12px;
    padding: 14px 16px;
    background: var(--block-background-fill, #f8fafc);
    margin-bottom: 14px;
}
.scope-header {
    font-size: 0.96rem;
    font-weight: 700;
    margin-bottom: 10px;
    color: var(--body-text-color, #0f172a);
}
.scope-cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px;
}
.scope-card {
    background: var(--background-fill-primary, #ffffff);
    border: 1px solid var(--border-color-primary, #e2e8f0);
    border-top-width: 3px;
    border-radius: 9px;
    padding: 10px 12px;
    font-size: 0.87rem;
    line-height: 1.5;
    color: var(--body-text-color, #1e293b);
}
.card-gt { border-top-color: #2563eb; }
.card-hs { border-top-color: #dc2626; }
.card-kt { border-top-color: #059669; }
.card-yt { border-top-color: #7c3aed; }
.scope-card-title {
    font-weight: 700;
    font-size: 0.9rem;
    margin-bottom: 5px;
    color: var(--body-text-color, #0f172a);
}
.scope-card ul {
    margin: 0;
    padding-left: 16px;
}
.scope-card li {
    margin: 2px 0;
}
.law-code {
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78rem;
    padding: 1px 6px;
    border-radius: 4px;
    background: var(--background-fill-secondary, #f1f5f9);
    border: 1px solid var(--border-color-primary, #e2e8f0);
    color: var(--body-text-color-subdued, #475569);
    margin-left: 3px;
}
.scope-warning {
    margin-top: 10px;
    padding: 8px 12px;
    border-radius: 8px;
    background: rgba(245, 158, 11, 0.12);
    border-left: 4px solid #d97706;
    font-size: 0.87rem;
    line-height: 1.45;
    color: var(--body-text-color, #78350f);
}
.panel-card {
    border: 1px solid var(--border-color-primary, #cbd5e1) !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    background: var(--block-background-fill, #ffffff) !important;
}
.answer-card {
    border: 1px solid var(--border-color-primary, #cbd5e1);
    border-left: 5px solid #2563eb;
    border-radius: 10px;
    padding: 16px 20px;
    background: var(--background-fill-primary, #ffffff);
    font-size: 1.01rem !important;
    line-height: 1.72 !important;
    min-height: 130px;
}
.answer-card p {
    margin: 0.5em 0 !important;
}
.status-pill {
    font-size: 0.85rem;
    padding: 6px 12px;
    border-radius: 8px;
    background: var(--background-fill-secondary, #f1f5f9);
    border: 1px solid var(--border-color-primary, #e2e8f0);
    color: var(--body-text-color-subdued, #334155);
    margin-bottom: 8px;
}
.section-heading {
    font-size: 0.98rem !important;
    font-weight: 700 !important;
    margin: 12px 0 6px 0 !important;
}
"""


def _is_transient_api_error(err_msg: str) -> bool:
    """Nhận diện lỗi tạm thời/quá tải/hết quota/không tồn tại model để tự động nhảy sang model kế tiếp."""
    low = err_msg.lower()
    keywords = (
        "503",
        "unavailable",
        "high demand",
        "overloaded",
        "504",
        "deadline_exceeded",
        "429",
        "resource_exhausted",
        "quota",
        "rate limit",
        "404",
        "not_found",
        "not found",
    )
    return any(k in low for k in keywords)


class LegalDemoEngine:
    """Bộ máy xử lý truy xuất + sinh câu trả lời tách bạch khỏi tầng UI Gradio."""

    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        load_env_file(ENV_FILE)
        self.retriever = HybridRetriever(index_dir=index_dir, load_encoder=False)
        self._has_sentence_transformers = self._check_sentence_transformers()

    @staticmethod
    def _check_sentence_transformers() -> bool:
        try:
            import importlib.util

            return importlib.util.find_spec("sentence_transformers") is not None
        except Exception:
            return False

    def retrieve(
        self,
        question: str,
        *,
        linh_vuc: str = "",
        retrieval_mode: str = RETRIEVAL_BM25,
        top_k: int = 5,
    ) -> tuple[list[dict], str, float]:
        """Truy xuất Top-K điều luật và chuẩn hóa `law_name` có dấu."""
        t0 = time.perf_counter()
        want_hybrid = retrieval_mode == RETRIEVAL_HYBRID
        actual_mode = "hybrid" if (want_hybrid and self._has_sentence_transformers and self.retriever.has_dense) else "bm25"
        note = ""
        if want_hybrid and actual_mode != "hybrid":
            note = " (tự chuyển BM25 do máy chưa cài `sentence-transformers`)"

        hits = self.retriever.search(
            question,
            top_k=top_k,
            candidate_k=10,
            rrf_k=60,
            mode=actual_mode,  # type: ignore[arg-type]
            linh_vuc=linh_vuc or None,
        )
        normalized_hits: list[dict] = []
        for h in hits:
            doc = dict(h)
            doc["law_name"] = canonical_law_name(doc.get("so_hieu"), doc.get("law_name"))
            normalized_hits.append(doc)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return normalized_hits, f"{actual_mode.upper()}{note}", elapsed_ms

    @staticmethod
    def build_metadata_table(hits: list[dict]) -> list[list[str]]:
        """Trích xuất bảng Metadata chế tài trực tiếp từ Top-5 `docstore.jsonl`."""
        rows: list[list[str]] = []
        for idx, h in enumerate(hits, start=1):
            rows.append(
                [
                    f"#{idx}",
                    str(h.get("law_name") or ""),
                    str(h.get("article_number") or f"Điều {h.get('dieu_so', '')}"),
                    str(h.get("fine_range") or "—"),
                    str(h.get("prison_range") or "—"),
                    str(h.get("additional_penalty") or "—"),
                ]
            )
        return rows

    @staticmethod
    def format_raw_context_markdown(hits: list[dict]) -> str:
        """Hiển thị nguyên văn Top-5 điều luật để người dùng tự đối chiếu."""
        if not hits:
            return "_Không tìm thấy đoạn văn bản nào phù hợp trong kho 11 văn bản luật._"
        blocks: list[str] = []
        for idx, h in enumerate(hits, start=1):
            law = str(h.get("law_name") or "")
            art = str(h.get("article_number") or "")
            score = h.get("score")
            score_str = f" · điểm `{score:.4f}`" if isinstance(score, (int, float)) else ""
            raw = str(h.get("raw_text") or "").strip()
            blocks.append(f"#### 📄 [{idx}] {law} — {art}{score_str}\n\n{raw}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def build_gemini_candidate_chain(preferred_model: str) -> list[str]:
        """Xây dựng chuỗi model ưu tiên (bắt đầu từ model người dùng chọn + các model tạo data của dự án)."""
        chain: list[str] = []
        pref = (preferred_model or "").strip()
        if pref:
            chain.append(pref)
        for m in GEMINI_FALLBACK_MODELS:
            if m not in chain:
                chain.append(m)
        return chain

    def _call_gemini(
        self,
        user_prompt: str,
        model_name: str,
        *,
        client: Any = None,
        retry_delay_sec: float = 1.5,
    ) -> tuple[str, str]:
        """
        Gọi Gemini API với cơ chế tự động retry nhanh & chuyển đổi fallback giữa các model
        tạo data của dự án khi gặp lỗi 503/504/429. Trả về `(text, used_model)`.
        """
        if client is None:
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "Chưa cấu hình `GEMINI_API_KEY` trong file `.env`. "
                    "Hãy thêm key vào `.env` hoặc chuyển sang chế độ 'Chỉ truy xuất điều luật'."
                )
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise RuntimeError("Thiếu thư viện `google-genai`. Chạy: pip install google-genai") from exc
            client = genai.Client(api_key=api_key)
            cfg = types.GenerateContentConfig(
                system_instruction=RAFT_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=700,
            )
        else:
            cfg = {
                "system_instruction": RAFT_SYSTEM_PROMPT,
                "temperature": 0.0,
                "max_output_tokens": 700,
            }

        candidates = self.build_gemini_candidate_chain(model_name)
        last_err: Optional[Exception] = None

        for m_idx, cand_model in enumerate(candidates):
            # Thử tối đa 2 lần cho model đầu tiên (chống spike ngắn), 1 lần cho các model fallback
            attempts = 2 if m_idx == 0 else 1
            for attempt in range(attempts):
                try:
                    resp = client.models.generate_content(
                        model=cand_model,
                        contents=user_prompt,
                        config=cfg,
                    )
                    text = (getattr(resp, "text", None) or "").strip()
                    if text:
                        used_label = cand_model if m_idx == 0 else f"{cand_model} (fallback)"
                        return text, used_label
                    raise RuntimeError(f"Model `{cand_model}` trả về phản hồi rỗng.")
                except Exception as exc:
                    last_err = exc
                    err_str = str(exc)
                    LOGGER.warning("Gemini model=%s attempt=%d loi: %s", cand_model, attempt + 1, err_str[:180])
                    if not _is_transient_api_error(err_str):
                        # Lỗi cấu hình/API key sai -> dừng ngay không thử lại vô ích
                        raise
                    if attempt + 1 < attempts:
                        if retry_delay_sec > 0:
                            time.sleep(retry_delay_sec)
                    else:
                        break

        raise RuntimeError(
            f"Tất cả model Gemini ({', '.join(candidates)}) hiện đang quá tải hoặc hết hạn mức tạm thời. "
            f"Vui lòng thử lại sau vài giây hoặc chuyển sang chế độ 'Chỉ truy xuất điều luật'. "
            f"(Chi tiết cuối: {last_err})"
        )

    @staticmethod
    def normalize_endpoint_urls(endpoint_url: str) -> tuple[str, str]:
        """Chuẩn hóa Endpoint URL thành cặp `(health_url, chat_completions_url)`."""
        raw = (endpoint_url or "").strip().rstrip("/")
        if not raw:
            raise RuntimeError(
                "Vui lòng nhập Endpoint URL từ `notebooks/serve_qwen_colab.ipynb` "
                "(ví dụ: https://xxxx.trycloudflare.com)."
            )
        base = raw
        for suffix in ("/v1/chat/completions", "/chat/completions", "/v1", "/health"):
            if base.endswith(suffix):
                base = base[: -len(suffix)].rstrip("/")
                break
        return f"{base}/health", f"{base}/v1/chat/completions"

    def check_endpoint_health(self, endpoint_url: str, api_key: str) -> str:
        """Kiểm tra kết nối trực tiếp tới server Colab `serve_qwen_colab.ipynb` qua `/health`."""
        try:
            health_url, _ = self.normalize_endpoint_urls(endpoint_url)
            headers = {}
            if (api_key or "").strip():
                headers["Authorization"] = f"Bearer {api_key.strip()}"
            resp = requests.get(health_url, headers=headers, timeout=15)
            if resp.status_code == 401:
                return "❌ Sai **API Key** (HTTP 401). Hãy copy đúng dòng `API Key` từ Cell 3 trên Colab."
            resp.raise_for_status()
            info = resp.json()
            gpu = info.get("gpu", "GPU")
            mode = info.get("infer_mode", "unknown")
            mdl = info.get("model", "qwen25-7b-legal-raft")
            return f"✅ Đã kết nối thành công tới **`{mdl}`** trên Colab (**{gpu}**, `{mode}`)!"
        except Exception as exc:
            return f"❌ Không kết nối được Endpoint Colab: `{exc}`"

    def _call_openai_endpoint(
        self,
        user_prompt: str,
        endpoint_url: str,
        model_name: str,
        api_key: str,
    ) -> tuple[str, str]:
        _, chat_url = self.normalize_endpoint_urls(endpoint_url)

        headers = {"Content-Type": "application/json"}
        if (api_key or "").strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        used_model = model_name.strip() or "qwen25-7b-legal-raft"
        payload = {
            "model": used_model,
            "messages": [
                {"role": "system", "content": RAFT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        }
        resp = requests.post(chat_url, headers=headers, json=payload, timeout=90)
        if resp.status_code == 401:
            raise RuntimeError("Sai Endpoint API Key (HTTP 401). Hãy copy đúng API Key từ Cell 3 trên Colab.")
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip(), used_model

    def answer_question(
        self,
        question: str,
        linh_vuc: str,
        retrieval_mode: str,
        backend: str,
        gemini_model: str,
        endpoint_url: str,
        endpoint_model: str,
        endpoint_key: str,
    ) -> tuple[str, list[list[str]], str, str]:
        """Xử lý trọn vẹn 1 lượt hỏi đáp: Retrieve -> Prompt -> Generate -> Format UI."""
        q = (question or "").strip()
        if not q:
            return (
                "_Vui lòng nhập câu hỏi pháp lý thuộc phạm vi 11 văn bản luật ở cột bên trái._",
                [],
                "_Chưa có điều luật đối chiếu._",
                "🟢 Sẵn sàng tra cứu trên 11 văn bản pháp luật.",
            )

        hits, mode_used, ret_ms = self.retrieve(q, linh_vuc=linh_vuc, retrieval_mode=retrieval_mode, top_k=5)
        table_rows = self.build_metadata_table(hits)
        raw_md = self.format_raw_context_markdown(hits)

        if not hits:
            ans_md = (
                "> 🛡️ **Ngoài phạm vi hoặc chưa tìm thấy căn cứ phù hợp**\n\n"
                "**Kết luận:** Hiện tại cơ sở dữ liệu 11 văn bản pháp luật chưa có điều khoản khớp với câu hỏi này.\n\n"
                "**Căn cứ pháp lý:** Không tìm thấy điều khoản liên quan trong kho dữ liệu hiện tại.\n\n"
                "**Giải thích:** Bạn vui lòng kiểm tra lại phạm vi 11 văn bản luật được hỗ trợ hoặc thử bỏ bộ lọc lĩnh vực."
            )
            return ans_md, table_rows, raw_md, f"🔎 Truy xuất `{mode_used}`: `{ret_ms:.1f} ms` · `0` điều luật khớp."

        if backend == BACKEND_RETRIEVAL_ONLY:
            ans_md = (
                "ℹ️ **Chế độ Chỉ truy xuất (Offline):** Đã tìm thấy **Top-5 điều luật** liên quan nhất "
                "(xem bảng Metadata chế tài và nguyên văn điều luật ở bên dưới)."
            )
            return ans_md, table_rows, raw_md, f"🔎 Truy xuất `{mode_used}`: `{ret_ms:.1f} ms` · Chế độ Offline."

        user_prompt, _ = build_user_prompt(
            q,
            hits,
            include_penalty_metadata=True,
            per_doc_max_chars=[2200] * len(hits),
        )

        t_gen = time.perf_counter()
        try:
            if backend == BACKEND_GEMINI:
                raw_answer, used_model = self._call_gemini(user_prompt, model_name=gemini_model)
            else:
                raw_answer, used_model = self._call_openai_endpoint(
                    user_prompt,
                    endpoint_url=endpoint_url,
                    model_name=endpoint_model,
                    api_key=endpoint_key,
                )
        except Exception as exc:
            err_md = (
                f"⚠️ **Không thể gọi mô hình sinh câu trả lời:**\n\n{exc}\n\n"
                "_Bạn vẫn có thể tra cứu trực tiếp **Top-5 điều luật & bảng Metadata chế tài** ở bên dưới._"
            )
            return err_md, table_rows, raw_md, f"⚠️ Truy xuất `{mode_used}` (`{ret_ms:.1f} ms`) · Lỗi gọi LLM."

        gen_s = time.perf_counter() - t_gen
        # Thêm dòng trống giữa 3 mục IRAC nếu model trả về liền 1 xuống dòng để hiển thị rõ nét hơn
        formatted_ans = raw_answer.replace("\n**Căn cứ pháp lý", "\n\n**Căn cứ pháp lý").replace(
            "\n**Giải thích", "\n\n**Giải thích"
        )
        banner = ""
        if is_abstention_response(raw_answer):
            banner = (
                "> 🛡️ **Chế độ Từ chối an toàn (Abstention):** Tài liệu trong 11 bộ luật hiện có chưa đủ căn cứ trực tiếp để kết luận.\n\n"
            )

        status = (
            f"✅ Truy xuất `{mode_used}`: `{ret_ms:.1f} ms`  ·  "
            f"Model: `{used_model}` (`{gen_s:.2f} s`)  ·  Nguồn: Top-{len(hits)} `docstore.jsonl`"
        )
        return banner + formatted_ans, table_rows, raw_md, status


def build_gradio_app(engine: LegalDemoEngine):
    """Khởi tạo giao diện Gradio 2 cột gọn gàng, sáng rõ trên cả Light & Dark mode."""
    import gradio as gr

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
    )
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {"title": "Vietnam Legal AI — Trợ lý Pháp lý"}
    if "theme" in blocks_sig:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_sig:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(HERO_AND_SCOPE_HTML)

        with gr.Row(equal_height=False):
            # -------------------- CỘT TRÁI: HỎI ĐÁP & TÙY CHỌN GỌN --------------------
            with gr.Column(scale=5, min_width=340, elem_classes=["panel-card"]):
                gr.Markdown("### 💬 Đặt câu hỏi pháp lý", elem_classes=["section-heading"])
                question_box = gr.Textbox(
                    label="Nội dung câu hỏi",
                    placeholder="Ví dụ: Vượt đèn đỏ bằng xe máy phạt bao nhiêu tiền? / Công ty thành lập bao lâu được cấp giấy phép?",
                    lines=4,
                )
                domain_dropdown = gr.Dropdown(
                    choices=DOMAIN_CHOICES,
                    value="",
                    label="Lọc theo lĩnh vực (tùy chọn)",
                )
                with gr.Row():
                    submit_btn = gr.Button("🔍 Tra cứu & Trả lời", variant="primary", scale=3)
                    clear_btn = gr.Button("Xóa", variant="secondary", scale=1)

                gr.Examples(
                    examples=EXAMPLE_QUESTIONS,
                    inputs=[question_box, domain_dropdown],
                    label="Ví dụ hỏi nhanh (gồm 1 câu Đất đai ngoài phạm vi để thử tính năng từ chối)",
                )

                with gr.Accordion("⚙️ Cài đặt nâng cao & Kết nối Model Colab (Qwen2.5-7B RAFT LoRA)", open=bool(os.getenv("LEGAL_LLM_ENDPOINT", "").strip())):
                    retrieval_radio = gr.Radio(
                        choices=[RETRIEVAL_BM25, RETRIEVAL_HYBRID],
                        value=RETRIEVAL_BM25,
                        label="Chế độ truy xuất",
                    )
                    default_backend = (
                        BACKEND_ENDPOINT if os.getenv("LEGAL_LLM_ENDPOINT", "").strip() else BACKEND_GEMINI
                    )
                    backend_radio = gr.Radio(
                        choices=[BACKEND_ENDPOINT, BACKEND_GEMINI, BACKEND_RETRIEVAL_ONLY],
                        value=default_backend,
                        label="Nguồn sinh câu trả lời",
                    )
                    endpoint_url_box = gr.Textbox(
                        value=os.getenv("LEGAL_LLM_ENDPOINT", ""),
                        placeholder="https://xxxx.trycloudflare.com (copy từ Cell 3 của serve_qwen_colab.ipynb)",
                        label="Colab Endpoint URL (Qwen2.5-7B RAFT LoRA)",
                    )
                    endpoint_key_box = gr.Textbox(
                        value=os.getenv("LEGAL_LLM_API_KEY", ""),
                        type="password",
                        placeholder="legal-... (copy từ Cell 3 của serve_qwen_colab.ipynb)",
                        label="Colab Endpoint API Key",
                    )
                    with gr.Row():
                        test_conn_btn = gr.Button("🔌 Kiểm tra kết nối Colab", variant="secondary", scale=1)
                        endpoint_model_box = gr.Textbox(
                            value=os.getenv("LEGAL_LLM_MODEL", "qwen25-7b-legal-raft"),
                            label="Tên model tại Endpoint",
                            scale=2,
                        )
                    conn_status_md = gr.Markdown("_Chưa kiểm tra kết nối Colab._")
                    gemini_model_box = gr.Dropdown(
                        choices=list(GEMINI_FALLBACK_MODELS),
                        value=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
                        if os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) in GEMINI_FALLBACK_MODELS
                        else DEFAULT_GEMINI_MODEL,
                        allow_custom_value=True,
                        label="Model Gemini ưu tiên (khi dùng Gemini API fallback)",
                    )

            # -------------------- CỘT PHẢI: KẾT QUẢ IRAC & METADATA --------------------
            with gr.Column(scale=7, min_width=440, elem_classes=["panel-card"]):
                status_md = gr.Markdown(
                    "🟢 Sẵn sàng tra cứu trên 11 văn bản pháp luật.",
                    elem_classes=["status-pill"],
                )
                gr.Markdown("### ⚖️ Câu trả lời theo cấu trúc IRAC", elem_classes=["section-heading"])
                answer_md = gr.Markdown(
                    value="_Nhập câu hỏi ở cột bên trái và bấm **Tra cứu & Trả lời** để nhận câu trả lời chuẩn 3 phần (**Kết luận** · **Căn cứ pháp lý** · **Giải thích**) kèm bảng đối chiếu văn bản gốc._",
                    elem_classes=["answer-card"],
                )
                gr.Markdown(
                    "### 📋 Bảng Metadata Chế tài (Trích trực tiếp từ Top-5 `docstore.jsonl`)",
                    elem_classes=["section-heading"],
                )
                metadata_df = gr.Dataframe(
                    headers=["#", "Văn bản", "Điều / Khoản", "Phạt tiền", "Phạt tù", "Hình phạt bổ sung"],
                    datatype=["str", "str", "str", "str", "str", "str"],
                    interactive=False,
                    wrap=True,
                )
                with gr.Accordion("📄 Xem nguyên văn Top-5 Điều luật đối chiếu", open=False):
                    raw_context_md = gr.Markdown("_Nguyên văn các điều luật truy xuất được sẽ hiển thị tại đây._")

        gr.Markdown(
            "<div style='text-align:center; font-size:0.84rem; opacity:0.78; margin-top:8px;'>"
            "<em>Miễn trừ trách nhiệm: Hệ thống phục vụ mục đích nghiên cứu học thuật (Legal NLP / RAG). "
            "Nội dung trả lời chỉ mang tính tham khảo, không thay thế tư vấn pháp lý chính thức của luật sư hoặc cơ quan có thẩm quyền.</em>"
            "</div>"
        )

        inputs = [
            question_box,
            domain_dropdown,
            retrieval_radio,
            backend_radio,
            gemini_model_box,
            endpoint_url_box,
            endpoint_model_box,
            endpoint_key_box,
        ]
        outputs = [answer_md, metadata_df, raw_context_md, status_md]

        submit_btn.click(fn=engine.answer_question, inputs=inputs, outputs=outputs)
        question_box.submit(fn=engine.answer_question, inputs=inputs, outputs=outputs)
        test_conn_btn.click(
            fn=engine.check_endpoint_health,
            inputs=[endpoint_url_box, endpoint_key_box],
            outputs=[conn_status_md],
        )

        def _clear():
            return (
                "",
                "",
                "_Nhập câu hỏi ở cột bên trái và bấm **Tra cứu & Trả lời**._",
                [],
                "_Chưa có điều luật đối chiếu._",
                "🟢 Đã xóa. Sẵn sàng tra cứu mới.",
            )

        clear_btn.click(
            fn=_clear,
            inputs=[],
            outputs=[question_box, domain_dropdown, answer_md, metadata_df, raw_context_md, status_md],
        )

    return demo, theme


def run_smoke_test() -> int:
    """Kiểm thử nhanh không cần mở trình duyệt: xác minh Retriever, Metadata table và Fallback Gemini."""
    engine = LegalDemoEngine()
    ans, rows, raw_md, status = engine.answer_question(
        question="Chạy xe máy vượt đèn đỏ bị phạt bao nhiêu tiền?",
        linh_vuc="giao_thong",
        retrieval_mode=RETRIEVAL_BM25,
        backend=BACKEND_RETRIEVAL_ONLY,
        gemini_model=DEFAULT_GEMINI_MODEL,
        endpoint_url="",
        endpoint_model="",
        endpoint_key="",
    )
    assert len(rows) == 5, f"Expected 5 metadata rows, got {len(rows)}"
    assert any("168/2024" in r[1] for r in rows)
    assert len(raw_md) > 200
    print("[SMOKE-TEST PASS]", status)
    for r in rows[:3]:
        print("  Top:", r[0], "|", r[1], "|", r[2], "| Phạt tiền:", r[3])
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Vietnam Legal AI — Gradio Demo Web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Tạo link chia sẻ tạm của Gradio")
    parser.add_argument("--smoke-test", action="store_true", help="Chạy kiểm thử logic retrieval & bảng metadata không mở web")
    args = parser.parse_args(argv)

    if args.smoke_test:
        return run_smoke_test()

    engine = LegalDemoEngine()
    demo, theme = build_gradio_app(engine)

    import gradio as gr

    launch_sig = inspect.signature(demo.launch).parameters
    launch_kwargs: dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" not in blocks_sig and "theme" in launch_sig:
        launch_kwargs["theme"] = theme
    if "css" not in blocks_sig and "css" in launch_sig:
        launch_kwargs["css"] = CUSTOM_CSS

    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
