# Thiết kế End-to-End Pipeline: Vietnam Legal AI (RAG + QLoRA)

Tài liệu này mô tả bản thiết kế kỹ thuật đầy đủ từ dữ liệu thô đến ứng dụng Demo Web cho hệ thống **Trợ lý Pháp lý AI Việt Nam**, tối ưu để chạy trên **máy cá nhân** kết hợp **Google Colab miễn phí (GPU T4 15GB VRAM)**.

> **Trạng thái hiện tại của dự án:**
> * **Đã hoàn thành:** Giai đoạn 1 (`src/data/crawl.py`), Giai đoạn 2 (`src/data/chunk.py`) với **11 văn bản luật / 2.614 Điều / 5.501 chunks** sẵn sàng trong `luat_chunks/all_chunks.jsonl`, và đã xây dựng sẵn script Giai đoạn 3 (`src/data/extract_schema.py`).
> * **Cần chạy & triển khai tiếp:** Chạy Pilot Giai đoạn 3 → Giai đoạn 4 → Giai đoạn 7 (Structuring → Synthetic Q&A → Hybrid Search → QLoRA Fine-tuning → Evaluation & Gradio App).

---

## 1. Kiến trúc tổng thể (End-to-End Architecture)

```mermaid
flowchart LR
    A["1. Raw Legal Docs<br/>luat_clean_docx/*.docx<br/>(ĐÃ XONG)"] --> B["2. Regex Structural Chunker<br/>luat_chunks/all_chunks.jsonl<br/>(ĐÃ XONG: 5.501 chunks)"]
    B --> C["3. LLM Structuring<br/>src/data/extract_schema.py<br/>data/structured/legal_kb.jsonl"]
    C --> D["4. Synthetic Q&A Gen<br/>src/03_generate_qa.py<br/>data/dataset/train & test.jsonl"]
    C --> E["5. Hybrid Search Index<br/>src/04_build_index.py<br/>FAISS (bge-m3) + BM25 + RRF"]
    D --> F["6. QLoRA Fine-tuning<br/>notebooks/train_qwen_colab.ipynb<br/>Qwen2.5-7B-Instruct (Colab T4)"]
    E --> F
    E --> G["7. Eval & Gradio Web App<br/>src/05_evaluate.py + app.py"]
    F --> G
```

---

## 2. Cấu trúc thư mục dự án (Cập nhật theo Workspace hiện tại)

Giữ nguyên toàn bộ kết quả đã làm ở `crawl/`, `chunk/`, `luat_clean_docx/`, `luat_chunks/` và mở rộng thêm các thư mục cho các giai đoạn tiếp theo:

```text
project/
├── docs/
│   └── pipeline_design.md          # Tài liệu thiết kế này
├── luat_raw_downloads/             # [ĐÃ XONG] HTML gốc + cache metadata Parquet
├── luat_clean_docx/                # [ĐÃ XONG] 11 văn bản luật .docx đã làm sạch
├── luat_chunks/                    # [ĐÃ XONG] Đầu vào trực tiếp cho Giai đoạn 3
│   ├── all_chunks.jsonl            # 5.501 chunks (chunk_id, text, raw_text, metadata)
│   ├── chunk_stats.json            # Báo cáo thống kê chất lượng chunking
│   └── per_doc/<linh_vuc>/*.jsonl  # File chunks tách riêng từng văn bản (tiện chạy Pilot)
├── data/
│   ├── structured/
│   │   └── legal_kb.jsonl          # [GĐ 3] Cơ sở tri thức có cấu trúc (tiền phạt, án tù, từ khóa...)
│   ├── dataset/
│   │   ├── train.jsonl             # [GĐ 4] 90% tập huấn luyện (chia theo chunk_id)
│   │   └── test.jsonl              # [GĐ 4] 10% tập kiểm thử (không rò rỉ điều luật)
│   └── index/
│       ├── faiss.index             # [GĐ 5] Vector index (BAAI/bge-m3)
│       ├── bm25.pkl                # [GĐ 5] BM25 lexical index
│       └── docstore.jsonl          # [GĐ 5] Mapping index -> bản ghi legal_kb
├── src/
│   ├── data/
│   │   ├── crawl.py                # [ĐÃ XONG] ELT thu thập văn bản luật -> .docx
│   │   ├── chunk.py                # [ĐÃ XONG] Regex chunking: Phần -> Chương -> Mục -> Điều -> Khoản
│   │   └── extract_schema.py       # [ĐÃ XONG] Gọi Gemini API Structured Outputs -> legal_kb.jsonl
│   ├── 03_generate_qa.py           # [GĐ 4] Sinh 4 nhóm câu hỏi Q&A + split 90/10
│   ├── 04_build_index.py           # [GĐ 5] Tạo FAISS + BM25 + hàm truy xuất lai RRF
│   ├── retriever.py                # [GĐ 5] Module Hybrid Retriever dùng chung cho Train/Eval/App
│   └── 05_evaluate.py              # [GĐ 7] Đo Recall@5 và độ chính xác mức phạt/án tù
├── notebooks/
│   └── train_qwen_colab.ipynb      # [GĐ 6] Fine-tune QLoRA Qwen2.5-7B-Instruct trên Colab T4
├── app.py                          # [GĐ 7] Giao diện Demo Web bằng Gradio
└── requirements.txt                # Danh sách thư viện Python cho pipeline
```

---

## 3. Tóm tắt phần đã hoàn thành (Giai đoạn 1 & 2)

| Hạng mục | Script | Đầu ra hiện có | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| **GĐ 1: Thu thập dữ liệu** | `src/data/crawl.py` | `luat_clean_docx/*/*.docx` (11 văn bản, 2.614 Điều) | Lấy từ dataset mở `th1nhng0/vietnamese-legal-documents` (nguồn `vbpl.vn`), tránh WAF 403, hỗ trợ bổ sung file thủ công qua `--transform-only`. |
| **GĐ 2: Hierarchical Chunking** | `src/data/chunk.py` | `luat_chunks/all_chunks.jsonl` (5.501 chunks) | Cắt chuẩn theo `Phần -> Chương -> Mục -> Điều -> Khoản` (`strategy=hybrid`, `max_dieu_chars=1200`), giữ nguyên các điểm `a), b), c)` và gắn contextual prefix ở đầu `text`. |

**Format 1 bản ghi đầu vào từ `luat_chunks/all_chunks.jsonl`:**

```json
{
  "chunk_id": "Nghi_dinh_168_2024_xu_phat_giao_thong__dieu_6__khoan_1",
  "text": "[Nghi dinh 168 2024 xu phat giao thong (168/2024/NĐ-CP) | Chương II ... | Điều 6. ...]\nĐiều 6. ...\n1. Phạt tiền từ ...",
  "raw_text": "Điều 6. ...\n1. Phạt tiền từ ...",
  "metadata": {
    "linh_vuc": "giao_thong",
    "ten_van_ban": "Nghi dinh 168 2024 xu phat giao thong",
    "so_hieu": "168/2024/NĐ-CP",
    "phan": null,
    "chuong": "Chương II - ...",
    "muc": "Mục 1 - ...",
    "dieu_so": "6",
    "dieu_tieu_de": "Xử phạt, trừ điểm giấy phép lái xe của người điều khiển xe ô tô...",
    "khoan_so": "1",
    "chunk_level": "khoan"
  }
}
```

---

## 4. Thiết kế chi tiết các giai đoạn cần triển khai (Giai đoạn 3 → 7)

### Giai đoạn 3: Trích xuất thực thể & Khung hình phạt (`src/data/extract_schema.py`)

**Mục tiêu:** Chuyển từng chunk văn bản luật trong `luat_chunks/all_chunks.jsonl` thành bản ghi JSON có cấu trúc chuẩn hóa để vừa phục vụ Hybrid Search vừa làm nguồn sinh Q&A.

* **Công cụ:** `google-genai` SDK với model `gemini-2.5-flash` + **Structured Outputs** (`response_mime_type="application/json"`, `response_schema=LegalKBSchema` bằng Pydantic) để ép đầu ra đúng schema 100%.
* **Đầu vào:** `luat_chunks/all_chunks.jsonl` (hoặc 1 file lẻ trong `luat_chunks/per_doc/` khi chạy Pilot).
* **Đầu ra:** `data/structured/legal_kb.jsonl` (dùng JSONL thay vì 1 mảng JSON lớn để ghi append theo từng chunk và hỗ trợ **checkpoint/resume**).

**Schema chuẩn (`LegalKBItem`):**

```json
{
  "chunk_id": "Bo_luat_Hinh_su_2015__dieu_260__khoan_1",
  "law_name": "Bộ luật Hình sự 2015 (100/2015/QH13)",
  "so_hieu": "100/2015/QH13",
  "linh_vuc": "hinh_su_dan_su",
  "article_number": "Điều 260, Khoản 1",
  "action_summary": "Vi phạm quy định về tham gia giao thông đường bộ gây thiệt hại cho người khác",
  "status": "Cấm",
  "has_penalty": true,
  "fine_range": "30.000.000 đồng đến 100.000.000 đồng",
  "prison_range": "01 năm đến 05 năm",
  "additional_penalty": "Cấm đảm nhiệm chức vụ, cấm hành nghề hoặc làm công việc nhất định từ 01 năm đến 05 năm",
  "keywords": ["tai nạn giao thông", "vi phạm giao thông", "đi tù", "phạt tiền"],
  "raw_text": "..."
}
```

**Lưu ý kỹ thuật (Data Engineering):**
1. **Checkpoint & Idempotency:** Khi khởi động, đọc tất cả `chunk_id` đã có trong `data/structured/legal_kb.jsonl` vào một `set` để bỏ qua khi chạy lại (resume khi gặp rate-limit RPM/RPD của Gemini API).
2. **Xử lý Điều luật không có chế tài:** Nhiều Điều chỉ mang tính định nghĩa, nguyên tắc (ví dụ `Điều 1. Phạm vi điều chỉnh`, `Điều 2. Giải thích từ ngữ`). Bổ sung trường boolean `has_penalty` và cho phép `fine_range`, `prison_range`, `additional_penalty` nhận giá trị `null` (hoặc `"Không quy định"`) thay vì để LLM tự suy diễn.
3. **Kiểm soát chi phí & Rate Limit:** Hỗ trợ cờ `--limit 20` và `--input <file.jsonl>` để chạy thử nghiệm Pilot trước, kèm retry exponential backoff khi gặp HTTP 429/503.

---

### Giai đoạn 4: Sinh dữ liệu huấn luyện tổng hợp (`src/03_generate_qa.py`)

**Mục tiêu:** Từ `data/structured/legal_kb.jsonl`, sinh bộ dữ liệu Q&A ngôn ngữ đời thường, đa dạng tình huống và tuyệt đối trung thực với văn bản gốc.

* **Đầu vào:** `data/structured/legal_kb.jsonl`
* **Đầu ra:**
  * `data/dataset/all_qa.jsonl` (bản gốc đầy đủ)
  * `data/dataset/train.jsonl` (90%)
  * `data/dataset/test.jsonl` (10%, giữ tối thiểu ~100–200 mẫu chuẩn để đánh giá)

**Logic sinh 4 nhóm câu hỏi (có điều kiện lọc thông minh):**
1. **Dạng Yes/No (Đúng/Sai tình huống đời thường):** Áp dụng cho mọi chunk có hành vi/quy định rõ ràng (ví dụ: *"Tôi lỡ vượt đèn đỏ lúc 2h sáng đường vắng thì có bị phạt không?"*).
2. **Dạng Hỏi tiền phạt:** Chỉ sinh khi `fine_range` khác `null` / `"Không quy định"`.
3. **Dạng Hỏi án tù:** Chỉ sinh khi `prison_range` khác `null` / `"Không quy định"`.
4. **Dạng Tra cứu điều luật:** Hỏi ngược từ hành vi/tình huống ra đúng số Điều, Khoản, tên Luật.

**Quy tắc vàng cho câu trả lời mẫu (`output`) — Công thức 3 phần bắt buộc:**
1. **Kết luận trực tiếp:** Trả lời thẳng trọng tâm (Có/Không; Phạt tiền từ X đến Y; Phạt tù từ A đến B năm).
2. **Căn cứ pháp lý:** Trích dẫn chính xác `article_number` và `law_name`.
3. **Giải thích chi tiết:** Tóm tắt điều kiện áp dụng, tình tiết tăng nặng/giảm nhẹ hoặc hình phạt bổ sung dựa duy nhất trên `raw_text`.

**Chiến lược chia Train/Test chống Data Leakage:**
* **Tuyệt đối không** `random_split` theo từng dòng Q&A.
* Phải thực hiện **Group Split (90% / 10%) theo `chunk_id`** (hoặc cặp `(so_hieu, dieu_so)`), đảm bảo toàn bộ 4 câu hỏi của cùng một Điều luật nằm hoàn toàn trong `train.jsonl` hoặc hoàn toàn trong `test.jsonl`.
* Mỗi mẫu Q&A lưu kèm `chunk_id` gốc (ground truth) để phục vụ tính `Recall@5` ở Giai đoạn 7.

---

### Giai đoạn 5: Xây dựng Hệ thống Truy xuất Lai (`src/04_build_index.py` & `src/retriever.py`)

**Mục tiêu:** Kết hợp tìm kiếm ngữ nghĩa (Semantic Search) và tìm kiếm từ khóa chính xác (Lexical Search) để không bị trượt khi người dùng hỏi đúng số điều luật (`"Điều 260"`, `"Nghị định 168"`) hoặc hỏi bằng ngôn ngữ đời thường.

* **Công cụ:**
  * Embedding: `BAAI/bge-m3` (`sentence-transformers` hoặc `FlagEmbedding`), chuẩn hóa vector L2 (`normalize_embeddings=True`).
  * Vector Store: `faiss-cpu` (`IndexFlatIP` — tương đương Cosine Similarity khi vector đã chuẩn hóa L2).
  * Keyword Search: `rank_bm25` (`BM25Okapi`) kèm tokenizer chuẩn hóa chữ thường + tách từ tiếng Việt (ví dụ `underthesea` hoặc regex giữ nguyên ký hiệu điều luật như `168/2024/nđ-cp`, `điều 260`).
* **Văn bản đưa vào đánh chỉ mục (`index_text`):**
  ```text
  {law_name} | {article_number} | {action_summary} | Từ khóa: {keywords} | {raw_text}
  ```
* **Thuật toán gộp kết quả — Reciprocal Rank Fusion (RRF):**
  1. Lấy **Top-3** (hoặc Top-10 ứng viên để tăng độ phủ) từ **FAISS**.
  2. Lấy **Top-3** (hoặc Top-10 ứng viên) từ **BM25**.
  3. Tính điểm RRF cho từng `chunk_id`:
     $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{FAISS}}(d)} + \frac{1}{k + \text{rank}_{\text{BM25}}(d)}, \quad k = 60$$
  4. Sắp xếp giảm dần theo điểm RRF, loại trùng lặp và trả về **Top-5 điều luật liên quan nhất**.
* **Đầu ra:** `data/index/faiss.index`, `data/index/bm25.pkl`, `data/index/docstore.jsonl`.

---

### Giai đoạn 6: Fine-tuning Model trên Google Colab (`notebooks/train_qwen_colab.ipynb`)

**Mục tiêu:** Huấn luyện model 7B có khả năng đọc Top-5 điều luật truy xuất được từ Giai đoạn 5 và trả lời đúng công thức 3 phần, không bịa đặt số tiền phạt hay mức án tù.

* **Môi trường:** Google Colab (GPU T4 15GB VRAM).
* **Model nền:** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`.
* **Chuẩn bị dữ liệu RAG-Aware Training:**
  * Trước khi train, chạy `src/retriever.py` trên từng câu hỏi trong `train.jsonl` để lấy **Top-5 chunks thực tế** (đảm bảo chunk ground-truth có mặt trong Top-5, trộn cùng 4 chunk nhiễu liên quan nhất từ Hybrid Search — gọi là *hard negatives* giúp model học cách chọn lọc đúng căn cứ và từ chối khi thiếu dữ liệu).
  * Nên thêm ~5–10% mẫu **Negative / Abstention** (câu hỏi không có đáp án trong Top-5 chunks) với câu trả lời mẫu: *"Hiện tại cơ sở dữ liệu pháp luật chưa có thông tin đầy đủ để trả lời chính xác câu hỏi này."*
* **Định dạng Prompt huấn luyện:**

```text
### Hệ thống:
Bạn là trợ lý pháp lý AI. Chỉ sử dụng thông tin trong phần [Căn cứ pháp luật] dưới đây để trả lời. Nếu thông tin không đủ, hãy nói rõ là chưa có dữ liệu, tuyệt đối không tự suy diễn mức phạt hay số năm tù.

### Căn cứ pháp luật:
{top_5_retrieved_json_chunks}

### Câu hỏi của người dùng:
{instruction}

### Trả lời:
{output}
```

* **Cấu hình QLoRA đề xuất cho GPU T4 15GB:**
  * `max_seq_length = 4096`, `load_in_4bit = True`
  * LoRA: `r = 16`, `lora_alpha = 16`, `lora_dropout = 0`, `target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
  * Training: `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4` (effective batch = 8), `learning_rate = 2e-4`, `num_train_epochs = 2–3`, `fp16 = True`, `optim = "adamw_8bit"`.
* **Lưu trữ:** Đẩy LoRA Adapter (~100 MB) lên Hugging Face Hub hoặc lưu vào Google Drive (`models/qwen2.5-7b-legal-lora/`).

---

### Giai đoạn 7: Đánh giá & Đóng gói Demo Web (`src/05_evaluate.py` & `app.py`)

#### 7.1. Đánh giá tự động trên `data/dataset/test.jsonl` (`src/05_evaluate.py`)
Đo đồng thời 2 tầng (Retrieval và Generation):
1. **Đánh giá Truy xuất (Retrieval Metrics):**
   * **Recall@5** (Mục tiêu **> 85%**): Tỷ lệ câu hỏi mà `ground_truth_chunk_id` nằm trong Top-5 trả về từ Hybrid Search.
   * **MRR@5** (Mean Reciprocal Rank): Đánh giá thứ hạng trung bình của điều luật đúng.
2. **Đánh giá Sinh câu trả lời (Generation Accuracy):**
   * **Citation Accuracy:** Kiểm tra câu trả lời có trích dẫn đúng `article_number` và `law_name` trong `legal_kb.jsonl` hay không.
   * **Numeric Factuality (Mức phạt tiền & Án tù):** Trích xuất các con số tiền phạt (`triệu đồng`, `đồng`) và thời hạn tù (`năm`, `tháng`) từ câu trả lời của model và so khớp với `fine_range` / `prison_range` gốc (kết hợp LLM-as-a-Judge chấm điểm 1–5).

#### 7.2. Giao diện Demo Web (`app.py` bằng Gradio)
* **Bố cục 2 cột trực quan:**
  * **Cột trái:** Khung nhập câu hỏi đời thường + lịch sử chat + bộ lọc tùy chọn theo lĩnh vực (`giao_thong`, `hinh_su_dan_su`, `kinh_te`, `y_te`).
  * **Cột phải:** Câu trả lời theo cấu trúc 3 phần (Kết luận → Căn cứ pháp lý → Giải thích chi tiết) **kèm bảng Metadata trích xuất trực tiếp từ Top-5 `legal_kb.jsonl`** gồm:
    * Tên văn bản & Số hiệu
    * Điều / Khoản
    * Mức phạt tiền (`fine_range`)
    * Mức phạt tù (`prison_range`)
    * Hình phạt bổ sung (`additional_penalty`)
* **Chế độ suy luận linh hoạt:** Hỗ trợ kết nối tới LoRA model đã deploy (vLLM / Colab Ngrok / Hugging Face Inference) hoặc fallback sang Gemini API khi demo trên máy cá nhân không có GPU.

---

## 5. Lộ trình triển khai thực tế (Khuyến nghị từng bước)

Không chạy thẳng toàn bộ 5.501 chunks ngay từ đầu. Thực hiện theo 4 mốc kiểm soát chất lượng:

1. **Bước 1 — Chạy Pilot 20 chunks (Bắt buộc trước khi scale):**
   * Chọn sẵn file `luat_chunks/per_doc/giao_thong/Nghi_dinh_168_2024_xu_phat_giao_thong.jsonl` (đã có sẵn 300 chunks xử phạt giao thông rất giàu `fine_range`).
   * Chạy `python src/data/extract_schema.py --input luat_chunks/per_doc/giao_thong/Nghi_dinh_168_2024_xu_phat_giao_thong.jsonl --limit 20`.
   * Kiểm tra thủ công 20 bản ghi JSON trong `data/structured/legal_kb.jsonl`: xác minh số tiền phạt, trạng thái `Cấm/Cho phép`, từ khóa có chuẩn xác 100% không trước khi chạy toàn bộ.
2. **Bước 2 — Scale Giai đoạn 3 & 4:**
   * Chạy `02_extract_schema.py` cho nhóm văn bản trọng tâm (ưu tiên `Nghi_dinh_168_2024`, `Bo_luat_Hinh_su_2015`, `Luat_Trat_tu_ATGT_duong_bo_2024` trước, sau đó mở rộng sang toàn bộ 11 văn bản).
   * Chạy `03_generate_qa.py` tạo `train.jsonl` (~1.800–2.000 mẫu cho đồ án) và `test.jsonl` (~200 mẫu).
3. **Bước 3 — Dựng Hybrid Search & Kiểm tra Recall@5 trước khi Fine-tune:**
   * Chạy `04_build_index.py` tạo `faiss.index` + `bm25.pkl`.
   * Chạy phần đo `Recall@5` của `05_evaluate.py` ngay trên `test.jsonl`. Nếu `Recall@5 < 85%`, tinh chỉnh lại `index_text` hoặc trọng số RRF trước khi mang sang Colab train.
4. **Bước 4 — Fine-tune trên Colab T4 & Chạy Demo `app.py`:**
   * Upload `train.jsonl`, `test.jsonl` và `data/index/` lên Google Drive, chạy `notebooks/train_qwen_colab.ipynb`.
   * Chạy đánh giá đầy đủ trên `test.jsonl` và khởi chạy giao diện Gradio `python app.py`.
