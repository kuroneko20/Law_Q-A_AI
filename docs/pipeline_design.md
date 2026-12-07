# Thiết kế End-to-End Pipeline: Vietnam Legal AI (Hybrid RAG + RAFT QLoRA)

Tài liệu này mô tả bản thiết kế kỹ thuật đầy đủ từ dữ liệu thô đến ứng dụng Demo Web cho hệ thống **Trợ lý Pháp lý AI Việt Nam**, tối ưu để chạy trên **máy cá nhân (CPU)** kết hợp **Google Colab Pro (GPU T4 / L4 / A100)**, bám sát phương pháp luận từ các công trình nghiên cứu Legal NLP đã công bố chính thức.

> **Trạng thái hiện tại của dự án:**
> * **Đã hoàn thành trọn vẹn (GĐ 1 → GĐ 5):**
>   * **GĐ 1 (`src/data/crawl.py`):** Thu thập **11 văn bản luật** (**2.614 Điều**) sạch sang `.docx`.
>   * **GĐ 2 (`src/data/chunk.py`):** Chia cấu trúc `Phần → Chương → Mục → Điều → Khoản` ra **5.501 chunks**.
>   * **GĐ 3 (`src/data/extract_schema.py`):** Trích xuất xong **5.501/5.501 bản ghi** trong `data/structured/legal_kb.jsonl` (gồm **670** chunk có khung án tù, **536** chunk có khung phạt tiền, **4.277** chunk quy định chung).
>   * **GĐ 4 & 4.5 (`src/data/generate_qa.py` + `src/data/curate_qa.py`):** Sinh & tinh lọc xong **6.519 mẫu Q&A tinh hoa** (`train.jsonl`: **5.847** | `test.jsonl`: **672**), đạt **100,00% độ phủ cấp Điều (`2.614/2.614 Điều`)**, **0% data leakage**, **100% IRAC 3 phần**, **100% Numeric Grounding**; kèm script đóng gói chuẩn Hugging Face Hub (`src/data/export_hf_dataset.py`).
>   * **GĐ 5 (`src/retrieval/*` + `notebooks/encode_bge_m3_colab.ipynb`):** Đã dựng xong toàn bộ `docstore.jsonl` (100% tên luật có dấu), `bm25.pkl`, `faiss.index` (`BAAI/bge-m3`, `IndexFlatIP`, `dim=1024`) và `train_query_embeddings.npy` cho GĐ 6. Nghiệm thu trên 672 mẫu `test.jsonl`: **Hybrid RRF ($k=60$) đạt Chunk Recall@5 = 96,73%** (`MRR@5 = 0.8531`, **Article Recall@5 = 97,32%**, vượt cổng 85% tới `+11,73 điểm %`).
> * **Đang triển khai (GĐ 4.6 — Nâng cấp Dataset Chuẩn Con người v2.0):**
>   * Đã hoàn thành Chặng 1 (`src/data/prepare_human_kit.py`, `src/data/generate_gforms_script.py` — 7 gói đa lĩnh vực qua Google Forms 1-Link Round-Robin Router) và thu thập được **67 câu hỏi thật từ 6 cộng tác viên** (`lexical_overlap` giảm từ `76,4%` xuống **`49,8%`**).
>   * Đã hoàn thành **Pha 2A (`src/data/upgrade_dataset.py --phase triage`)** theo chuẩn **ViLexNorm (EACL 2024)**: giữ `57` câu hợp lệ (`26` `test_benchmark`, `31` `train_seed`, `mean_overlap = 52,29%`), sửa nhẹ 3 lỗi chính tả (giữ nguyên khẩu ngữ & `question_raw`), và chuyển `10` câu `off_topic`/demoted sang kho học văn phong `style_exemplars_only` (chi tiết tại [`docs/human_centric_dataset_upgrade.md`](./human_centric_dataset_upgrade.md)).
>   * *Kế tiếp của GĐ 4.6:* Chạy Pha 2B (Few-Shot Low-Overlap `< 55%`), Pha 2C (Multi-Hop đa điều luật) & Pha 2D (dọn 7 câu tự quy chiếu mờ, xuất Schema v2.0) trước khi xuất bản Hugging Face Hub v2.0.
> * **Kế hoạch triển khai tiếp (GĐ 6 → GĐ 7):** Đóng gói `train_raft.jsonl` & Fine-tune QLoRA `Qwen2.5-7B-Instruct` trên Colab Pro → Đánh giá đa tầng (`src/eval/evaluate.py`) & Demo Web (`app.py`).

---

## 1. Cơ sở học thuật tham chiếu (Academic Foundations)

Thiết kế pipeline kế thừa trực tiếp kỹ thuật từ 5 nhóm công trình uy tín:

| Paper / Benchmark | Công bố | Kỹ thuật áp dụng vào Pipeline |
| :--- | :--- | :--- |
| **RAFT** (*Zhang et al., UC Berkeley*) | `arXiv:2403.10131` | Đóng gói dữ liệu train theo tỷ lệ $P\%$ *(1 Oracle + 4 Hard-Negative Distractors)* và $(1-P)\%$ *(chỉ Distractors → từ chối trả lời)*; câu trả lời kèm lập luận và trích dẫn nguyên văn ngắn (*verbatim citation*). |
| **DISC-LawLLM** (*Yue et al., Fudan Univ.*) | `arXiv:2309.11325` | Chuẩn hóa câu trả lời theo **Tam đoạn luận pháp lý (Legal Syllogism)** (*Quy phạm → Áp dụng → Kết luận*) và đa dạng hóa loại tác vụ hỏi đáp. |
| **LegalBench & LegalBench-RAG** (*Guha et al., Stanford*; *Pipitone & Alami*) | NeurIPS 2023 (`arXiv:2308.11462`), `arXiv:2408.10343` | Chuẩn lập luận **IRAC** và tách bạch đánh giá tầng **Retrieval (Recall@k trên đúng điều khoản)** với tầng **Generation**. |
| **SaulLM-7B** (*Colombo et al., Equall.ai*) | `arXiv:2403.03883` | Dùng backbone **7B** kết hợp **LoRA trên đủ 7 lớp linear** (`q, k, v, o, gate, up, down`) với tỷ lệ khuyến nghị **$r = 16, \alpha = 32$** ($\alpha = 2r$). |
| **ALQAC / VLSP-LegalSLM / ViLegalLM** | ACL Anthology & arXiv | Phân tách rạch ròi bài toán LQA tiếng Việt thành **Yes/No** (đo Accuracy/F1) và **Free-Text** (gắn cặp `law_name, article_number`); dùng **Qwen2.5 4-bit QLoRA (Unsloth)** + **Hybrid Search (BM25 + Dense Embedding)**. |

---

## 2. Kiến trúc tổng thể (End-to-End Architecture)

```mermaid
flowchart LR
    A["1. Raw Legal Docs<br/>luat_clean_docx/*.docx<br/>(ĐÃ XONG: 11 văn bản)"] --> B["2. Structural Chunker<br/>src/data/chunk.py<br/>(ĐÃ XONG: 5.501 chunks)"]
    B --> C["3. LLM Structuring<br/>src/data/extract_schema.py<br/>(ĐÃ XONG: legal_kb.jsonl)"]
    C --> D["4 & 4.5. Q&A Gen + Curation<br/>generate_qa.py + curate_qa.py<br/>(ĐÃ XONG: 6.519 Q&A | 100% Điều)"]
    C --> E["5. Hybrid Search Index<br/>src/retrieval/ + Colab bge-m3<br/>(ĐÃ XONG | RRF R@5=96.73%)"]
    D --> F["6. RAFT Packing & QLoRA<br/>notebooks/train_qwen_colab.ipynb<br/>(KẾ HOẠCH: Qwen2.5-7B r=16)"]
    E --> F
    E --> G["7. Eval & Gradio Web App<br/>src/eval/evaluate.py + app.py<br/>(KẾ HOẠCH)"]
    F --> G
```

---

## 3. Cấu trúc thư mục dự án

```text
project/
├── docs/
│   ├── pipeline_design.md               # Tài liệu thiết kế tổng thể (file này)
│   ├── qa_prompt_spec.md                # Đặc tả Prompt & Schema Q&A (ALQAC + IRAC + RAFT)
│   ├── qa_data_generation_guide.md      # Quy trình tạo, hậu kiểm & chia tập Q&A (GĐ 4)
│   ├── phase4_qa_evaluation_report.md   # Báo cáo nghiệm thu GĐ 4 & 4.5
│   ├── dataset_upgrade_roadmap.md       # Lộ trình nâng cấp Dataset v2.0 (GĐ 4.6)
│   └── human_centric_dataset_upgrade.md # Đặc tả chuẩn hóa ngôn ngữ con người & kết quả Pha 2A
├── luat_raw_downloads/                # [ĐÃ XONG - gitignore] HTML gốc + metadata Parquet
├── luat_clean_docx/                   # [ĐÃ XONG] 11 văn bản luật .docx đã làm sạch
├── luat_chunks/                       # [ĐÃ XONG - gitignore] 5.501 chunks JSONL
├── data/
│   ├── structured/
│   │   └── legal_kb.jsonl             # [ĐÃ XONG] 5.501 bản ghi JSON có cấu trúc
│   ├── dataset/
│   │   ├── all_qa.jsonl               # [ĐÃ XONG - gitignore] 6.519 mẫu Q&A sạch
│   │   ├── train.jsonl                # [ĐÃ XONG] 5.847 mẫu huấn luyện (90%, Group Split theo Điều)
│   │   ├── test.jsonl                 # [ĐÃ XONG] 672 mẫu kiểm thử sạch (10%, 0% rò rỉ)
│   │   ├── qa_stats.json              # [ĐÃ XONG] Báo cáo kiểm định tự động (100% độ phủ Điều)
│   │   └── train_raft.jsonl           # [GĐ 6] Tập train đã đóng gói Oracle + Distractors (RAFT)
│   └── index/                         # [GĐ 5 - gitignore]
│       ├── docstore.jsonl             # [ĐÃ XONG] 5.501 bản ghi đã chuẩn hóa tên luật có dấu
│       ├── bm25.pkl                   # [ĐÃ XONG] BM25Okapi lexical index
│       ├── faiss.index                # [ĐÃ XONG] Vector index (BAAI/bge-m3, IndexFlatIP)
│       ├── index_meta.json            # [ĐÃ XONG] Metadata & SHA-256 checksum thứ tự chunk_id
│       └── retrieval_eval_report.json # [ĐÃ XONG] Báo cáo nghiệm thu BM25 vs FAISS vs Hybrid RRF
├── src/
│   ├── data/
│   │   ├── crawl.py                   # [ĐÃ XONG] ELT tải văn bản từ Hugging Face -> .docx
│   │   ├── chunk.py                   # [ĐÃ XONG] Regex chunking: Phần -> Chương -> Mục -> Điều -> Khoản
│   │   ├── extract_schema.py          # [ĐÃ XONG] Micro-batching Gemini Structured Outputs -> legal_kb.jsonl
│   │   ├── generate_qa.py             # [ĐÃ XONG] Stratified sampling + sinh Q&A + Data QA + Group Split
│   │   ├── curate_qa.py               # [ĐÃ XONG] GĐ 4.5: Tinh lọc, Query Rewriting & phủ 100% Điều luật
│   │   ├── prepare_human_kit.py       # [ĐÃ XONG] GĐ 4.6 Chặng 1: Chia 7 gói đọc đa lĩnh vực & phiếu chấm tay
│   │   ├── generate_gforms_script.py  # [ĐÃ XONG] GĐ 4.6 Chặng 1: Sinh Apps Script 1-Link Router 7 Google Forms
│   │   ├── upgrade_dataset.py         # [ĐANG CHẠY 2B-2D] GĐ 4.6 Chặng 2: Triage (xong 2A) + Low-Overlap + Multi-Hop
│   │   └── export_hf_dataset.py       # [ĐÃ XONG] Đóng gói & đăng Hugging Face Hub (qa + corpus, cc-by-nc-4.0)
│   ├── retrieval/
│   │   ├── text_utils.py              # [ĐÃ XONG] Chuẩn hóa tên luật có dấu, index_text & tokenizer pháp lý
│   │   ├── build_index.py             # [ĐÃ XONG] Dựng Docstore + BM25 + FAISS (hỗ trợ --from-embeddings)
│   │   └── retriever.py               # [ĐÃ XONG] Hybrid Retriever (RRF k=60) + CLI đo Recall@5/MRR@5
│   └── eval/
│       └── evaluate.py                # [GĐ 7] Đo Recall@5, MRR@5, Yes/No F1, Citation & Numeric Factuality
├── notebooks/
│   ├── encode_bge_m3_colab.ipynb      # [ĐÃ XONG] Encode BAAI/bge-m3 trên Colab Pro -> .npy bundle
│   └── train_qwen_colab.ipynb         # [GĐ 6] Fine-tune QLoRA Qwen2.5-7B-Instruct trên Colab Pro
├── app.py                             # [GĐ 7] Giao diện Demo Web bằng Gradio
└── .env.example                       # Mẫu biến môi trường (GEMINI_API_KEY, GEMINI_MODEL)
```

---

## 4. Tóm tắt phần đã hoàn thành (Giai đoạn 1 → Giai đoạn 5)

| Giai đoạn | Script / Notebook | Đầu ra hiện có | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| **GĐ 1: Crawl ELT** | `src/data/crawl.py` | `luat_clean_docx/*/*.docx` (11 văn bản, 2.614 Điều) | Lấy từ `th1nhng0/vietnamese-legal-documents` (nguồn `vbpl.vn`), metadata-first tránh sai `ItemID` và tránh WAF 403. |
| **GĐ 2: Chunking** | `src/data/chunk.py` | `luat_chunks/all_chunks.jsonl` (5.501 chunks) | Cắt theo `Phần → Chương → Mục → Điều → Khoản` (`strategy=hybrid`, `max_dieu_chars=1200`), gắn contextual header. |
| **GĐ 3: Structuring** | `src/data/extract_schema.py` | `data/structured/legal_kb.jsonl` (5.501 bản ghi) | Dùng `gemini-3.1-flash-lite` + Pydantic Structured Outputs, micro-batching (`batch_size=6`), checkpoint/resume và model cooldown 429. |
| **GĐ 4 & 4.5: Q&A Gen + Curation** | `src/data/generate_qa.py`, `src/data/curate_qa.py`, `export_hf_dataset.py` | `train.jsonl` (5.847), `test.jsonl` (672), `qa_stats.json` | Tổng **6.519 mẫu tinh hoa**, đạt **100,00% độ phủ Điều (`2.614/2.614`)**, **0% leakage**, **100% IRAC & Numeric Grounding**, `Yes/No` `62,2% Có / 37,8% Không`. |
| **GĐ 5: Hybrid Retrieval** | `src/retrieval/*`, `notebooks/encode_bge_m3_colab.ipynb` | `faiss.index`, `bm25.pkl`, `docstore.jsonl`, `retrieval_eval_report.json` | Đã dựng đủ FAISS (`BAAI/bge-m3`) + BM25 + RRF (`k=60`); nghiệm thu trên 672 mẫu `test.jsonl`: **Chunk R@5 = 96,73%**, **MRR@5 = 0.8531**, **Article R@5 = 97,32%** (PASS cổng ≥ 85%). |

---

## 5. Thiết kế chi tiết các giai đoạn cần triển khai (Giai đoạn 4 → 7)

### Giai đoạn 4: Sinh dữ liệu Q&A & Hậu kiểm tự động (`src/data/generate_qa.py`)

> Chi tiết Prompt và quy trình Data QA xem tại [`docs/qa_prompt_spec.md`](./qa_prompt_spec.md) và [`docs/qa_data_generation_guide.md`](./qa_data_generation_guide.md).

* **Đầu vào:** `data/structured/legal_kb.jsonl` (5.501 bản ghi).
* **Lấy mẫu phân tầng (Stratified Sampling — tránh loãng dữ liệu):**
  * Lấy **100%** các chunk có chế tài (`has_penalty = true`: **670** án tù + **536** tiền phạt).
  * Chọn lọc đại diện **~400–600** chunk quan trọng từ nhóm `has_penalty = false` (loại bỏ các điều khoản thi hành/hiệu lực thuần túy).
  * Quy mô mục tiêu: **~2.500–3.500 cặp Q&A** sạch (điểm ngọt cho QLoRA 7B trên Colab T4).
* **Phân loại câu hỏi chuẩn ALQAC (tối đa 4 câu/chunk theo điều kiện dữ liệu):**
  1. `yes_no` (`answer_type="yes_no"`): Tình huống đời thường, kiểm soát tỷ lệ `"Có"` / `"Không"` không lệch quá 70/30.
  2. `fine_inquiry` (`answer_type="free_text"`): Chỉ sinh khi `fine_range != null`.
  3. `prison_inquiry` (`answer_type="free_text"`): Chỉ sinh khi `prison_range != null`.
  4. `statute_lookup` (`answer_type="free_text"`): Hỏi ngược từ hành vi ra Điều, Khoản, Tên luật.
* **Cấu trúc trả lời (IRAC / Legal Syllogism + RAFT Grounding):**
  * Bắt buộc xuống dòng rõ 3 mục: `**Kết luận:**` → `**Căn cứ pháp lý:**` → `**Giải thích áp dụng / chi tiết:**` (có trích dẫn nguyên văn ngắn cụm từ khóa pháp lý từ `raw_text`).
  * Lưu kèm `short_answer` chuẩn hóa (`"Có"`/`"Không"`, hoặc đúng `fine_range`/`prison_range`) để chấm điểm tự động.
* **Hậu kiểm tự động & Chia tập chống rò rỉ:**
  * Tự động loại mẫu lỗi schema, thiếu số Điều trong `answer`, rò rỉ từ khóa kỹ thuật (`raw_text`, `JSON`), hoặc vi phạm điều kiện chế tài.
  * **Stratified Group Split 90/10 theo `chunk_id`** (hoặc `(so_hieu, dieu_so)`) → `data/dataset/train.jsonl` (90%) và `data/dataset/test.jsonl` (10%, tối thiểu 200 mẫu sạch).

---

### Giai đoạn 5: Hệ thống Truy xuất Lai (`src/retrieval/build_index.py` & `retriever.py`)

* **Công cụ:**
  * Dense Embedding: `BAAI/bge-m3` (`normalize_embeddings=True`) + `faiss-cpu` (`IndexFlatIP` — Cosine Similarity).
  * Lexical Search: `rank_bm25` (`BM25Okapi`) kèm tokenizer tiếng Việt giữ nguyên ký hiệu văn bản (`168/2024/nđ-cp`, `điều 260`).
* **Văn bản đánh chỉ mục (`index_text`):** Chuẩn hóa `law_name` sang tiếng Việt có dấu theo `LAW_CANONICAL_NAMES` (đồng bộ với tập Q&A sau GĐ 4.5):
  ```text
  {law_name} | {article_number} | {action_summary} | Từ khóa: {keywords} | {raw_text}
  ```
* **Phân bổ hạ tầng:** Dựng `docstore.jsonl`, `bm25.pkl`, `faiss.index` (`--from-embeddings`) và chạy RRF/đánh giá trên **máy cá nhân (CPU)**; chạy batch encode `BAAI/bge-m3` trên **Colab Pro** qua `notebooks/encode_bge_m3_colab.ipynb` (~2–3 phút) để tiết kiệm thời gian và Compute Units.
* **Gộp hạng Reciprocal Rank Fusion (RRF):**
  * Lấy Top-10 ứng viên từ **FAISS** + Top-10 từ **BM25**, tính điểm RRF ($k = 60$):
    $$\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{FAISS}}(d)} + \frac{1}{60 + \text{rank}_{\text{BM25}}(d)}$$
  * Loại trùng lặp và trả về **Top-5 điều luật liên quan nhất**.
* **Kết quả nghiệm thu cổng kiểm định (`Recall@5 >= 85%`) trên toàn bộ 672 mẫu `test.jsonl` — `[PASS]`:**

  | Phương pháp | Chunk R@1 | Chunk R@3 | **Chunk R@5** | Chunk R@10 | Chunk MRR@5 | Article R@5 | Latency (CPU) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `BM25-only` (`BM25Okapi`) | 71,88% | 89,58% | **93,90%** | 96,73% | 0.8101 | 95,83% | 18,96 ms |
  | `Dense-only` (`BAAI/bge-m3` FAISS) | 73,21% | 90,62% | **94,79%** | 97,62% | 0.8230 | 95,98% | 1,54 ms |
  | **`Hybrid RRF (k=60)`** | **76,93%** | **93,15%** | **96,73%** | **98,21%** | **0.8531** | **97,32%** | 20,53 ms |

---

### Giai đoạn 6: Đóng gói RAFT & QLoRA Fine-tuning trên Colab (`notebooks/train_qwen_colab.ipynb`)

* **Môi trường:** Google Colab (GPU T4 15GB VRAM).
* **Model nền:** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`.
* **Đóng gói dữ liệu chuẩn RAFT (`data/dataset/train_raft.jsonl`):**
  * **$P = 85\text{–}90\%$ mẫu (Oracle + 4 Hard-Negative Distractors):** Chạy `retriever.py` trên từng câu hỏi trong `train.jsonl` để lấy 4 chunk nhiễu giống thật nhất trộn ngẫu nhiên vị trí với 1 chunk Oracle (đáp án đúng).
  * **$(1 - P) = 10\text{–}15\%$ mẫu (Distractors Only — Abstention):** Cố tình loại chunk Oracle ra khỏi Top-5, chỉ giữ 5 chunk nhiễu và gán câu trả lời mẫu từ chối: *"Hiện tại cơ sở dữ liệu pháp luật được cung cấp chưa có thông tin đầy đủ để kết luận chính xác câu hỏi này..."* để triệt tiêu ảo giác số phạt tiền / năm tù.
* **Định dạng Prompt huấn luyện:**

```text
### Hệ thống:
Bạn là trợ lý pháp lý AI Việt Nam. Chỉ sử dụng thông tin trong phần [Căn cứ pháp luật] dưới đây để trả lời theo bố cục 3 phần (Kết luận, Căn cứ pháp lý, Giải thích chi tiết). Nếu tài liệu không đủ thông tin, hãy nói rõ là chưa có dữ liệu, tuyệt đối không tự suy diễn mức phạt tiền hay số năm tù.

### Căn cứ pháp luật:
{top_5_retrieved_json_chunks}

### Câu hỏi của người dùng:
{question}

### Trả lời:
{answer}
```

* **Cấu hình QLoRA (theo khuyến nghị SaulLM-7B & các paper ALQAC):**
  * `max_seq_length = 4096`, `load_in_4bit = True`
  * LoRA: **`r = 16`**, **`lora_alpha = 32`** ($\alpha = 2r$), `lora_dropout = 0`, `target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
  * Training: `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4` (effective batch = 8), `learning_rate = 2e-4`, `lr_scheduler_type = "cosine"`, `warmup_ratio = 0.05`, `num_train_epochs = 2`, `fp16 = True`, `optim = "adamw_8bit"`.
* **Lưu trữ:** Đẩy LoRA Adapter (~100–160 MB) lên Hugging Face Hub hoặc Google Drive (`models/qwen2.5-7b-legal-lora/`).

---

### Giai đoạn 7: Đánh giá đa tầng & Demo Web (`src/eval/evaluate.py` & `app.py`)

#### 7.1. Đánh giá tách bạch 2 tầng trên `data/dataset/test.jsonl` (chuẩn LegalBench-RAG & ALQAC)
1. **Tầng Retrieval:**
   * **Recall@5** (Mục tiêu **> 85%**) và **MRR@5**.
2. **Tầng Generation:**
   * **Yes/No Accuracy & Macro-F1** (so khớp `short_answer` `"Có"`/`"Không"` chuẩn ALQAC Task 2).
   * **Citation Accuracy:** Kiểm tra trích dẫn đúng `article_number` và `law_name`.
   * **Numeric Factuality:** So khớp tự động con số tiền phạt (`đồng`, `triệu đồng`) và thời hạn tù (`tháng`, `năm`) với `legal_kb.jsonl` gốc.
   * **Abstention Rate:** Kiểm tra trên ~30 câu hỏi ngoài phạm vi 11 bộ luật xem model có từ chối trung thực thay vì bịa đặt không.

#### 7.2. Giao diện Demo Web (`app.py` bằng Gradio)
* **Cột trái:** Khung chat + bộ lọc tùy chọn theo lĩnh vực (`giao_thong`, `hinh_su_dan_su`, `kinh_te`, `y_te`).
* **Cột phải:** Câu trả lời 3 phần chuẩn IRAC **kèm bảng Metadata trích xuất trực tiếp từ Top-5 `legal_kb.jsonl`** (Tên luật, Điều/Khoản, Mức phạt tiền, Mức phạt tù, Hình phạt bổ sung).
* **Chế độ suy luận:** Hỗ trợ LoRA model đã train (vLLM / Colab Ngrok / HF Inference) và fallback sang Gemini API khi demo trên máy không có GPU.

---

## 6. Lộ trình triển khai tiếp theo

1. **Chặng 1 — Giai đoạn 4 & 4.5 (`src/data/generate_qa.py`, `src/data/curate_qa.py`) — `[ĐÃ HOÀN THÀNH]`:**
   * Đã sinh, tinh lọc và phủ **100% Điều luật (`2.614/2.614 Điều`)** với **6.519 mẫu Q&A** (`train.jsonl`: 5.847, `test.jsonl`: 672, `0%` leakage, `100%` IRAC & Numeric Grounding).
2. **Chặng 2 — Giai đoạn 5 (`src/retrieval/` & `notebooks/encode_bge_m3_colab.ipynb`) — `[ĐÃ HOÀN THÀNH]`:**
   * Đã dựng xong `docstore.jsonl`, `bm25.pkl`, `faiss.index` (`BAAI/bge-m3`, `IndexFlatIP`) và `train_query_embeddings.npy`; nghiệm thu **Hybrid RRF ($k=60$)** trên 672 mẫu `test.jsonl` đạt **Chunk Recall@5 = 96,73%** (`MRR@5 = 0.8531`, **Article Recall@5 = 97,32%** — PASS vượt cổng 85%).
3. **Chặng 3 — Giai đoạn 6 & 7 (`notebooks/train_qwen_colab.ipynb`, `src/eval/evaluate.py`, `app.py`) — `[KẾ HOẠCH]`:**
   * Dùng `retriever.py` + `train_query_embeddings.npy` đóng gói `train_raft.jsonl` (85–90% Oracle+Distractors, 10–15% Abstention), train QLoRA `Qwen2.5-7B-Instruct` trên Colab Pro (`r=16, alpha=32`, 2 epochs), chấm điểm đầy đủ 2 tầng trên `test.jsonl` (672 mẫu) và chạy demo Gradio.
