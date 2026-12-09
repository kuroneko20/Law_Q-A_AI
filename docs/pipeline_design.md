# Thiết kế Kiến trúc 2 Pipeline End-to-End: Vietnam Legal AI (Hybrid RAG + RAFT QLoRA)

Tài liệu này mô tả bản thiết kế kỹ thuật đầy đủ của dự án **Trợ lý Pháp lý AI Việt Nam**, được tổ chức rạch ròi thành **2 Pipeline độc lập** tối ưu cho **máy cá nhân (CPU)** kết hợp **Google Colab Pro (GPU T4 / L4 / A100)**, bám sát phương pháp luận từ các công trình nghiên cứu Legal NLP và Vietnamese Colloquial NLP đã công bố chính thức:

1. **PIPELINE I — Data Engineering & Human-Centric Dataset Creation (Stage 1 → Stage 5):** `[ĐÃ HOÀN THÀNH 100%]` — Xây dựng kho tri thức pháp lý 5.501 chunks và bộ dữ liệu Q&A **v2.1** gồm **6.997 mẫu** (`train`: 6.243, `test`: 687, `test_real_queries`: 26, `test_multihop`: 41), đạt **100% độ phủ 2.614 Điều**, **0% leakage**, **100% IRAC & Numeric Grounding**, tích hợp **Human-in-the-Loop**, **Multi-Hop**, **ViLexNorm** và **Human Spot-Check (50 mẫu)**.
2. **PIPELINE II — Hybrid RAG, RAFT QLoRA Training & Evaluation (Stage 6 → Stage 8):** `[ĐÃ XONG STAGE 6 — KẾ TIẾP STAGE 7]` — Hệ thống truy xuất lai (`BAAI/bge-m3` FAISS + `BM25` + `RRF`), đóng gói ngữ cảnh `RAFT`, tinh chỉnh `Qwen2.5-7B-Instruct` QLoRA trên Colab Pro, đánh giá tách tầng và Demo Web `Gradio`.

---

## 1. Cơ sở Học thuật Tham chiếu (Academic Foundations)

| Paper / Benchmark | Công bố | Kỹ thuật áp dụng vào 2 Pipeline |
| :--- | :--- | :--- |
| **RAFT** (*Zhang et al., UC Berkeley*) | `arXiv:2403.10131` | Đóng gói dữ liệu train theo tỷ lệ $P\%$ *(1 Oracle + 4 Hard-Negative Distractors)* và $(1-P)\%$ *(chỉ Distractors → từ chối trả lời)*; câu trả lời kèm lập luận và trích dẫn nguyên văn ngắn (*verbatim citation*). |
| **DISC-LawLLM** (*Yue et al., Fudan Univ.*) | `arXiv:2309.11325` | Chuẩn hóa câu trả lời theo **Tam đoạn luận pháp lý (Legal Syllogism)** (*Kết luận → Căn cứ pháp lý → Giải thích áp dụng*) và đa dạng hóa tác vụ hỏi đáp. |
| **LegalBench & LegalBench-RAG** (*Guha et al., Stanford*; *Pipitone & Alami*) | NeurIPS 2023 (`arXiv:2308.11462`), `arXiv:2408.10343` | Chuẩn lập luận **IRAC**, hỗ trợ câu hỏi đa điều luật (`multi_hop`, `evidence_chunk_ids`) và tách bạch đánh giá tầng **Retrieval** với tầng **Generation**. |
| **SaulLM-7B** (*Colombo et al., Equall.ai*) | `arXiv:2403.03883` | Dùng backbone **7B** kết hợp **LoRA trên đủ 7 lớp linear** (`q, k, v, o, gate, up, down`) với tỷ lệ khuyến nghị **$r = 16, \alpha = 32$** ($\alpha = 2r$). |
| **ALQAC / VLSP-LegalSLM / Natural Questions** | ACL Anthology / TACL | Phân tách **Yes/No** và **Free-Text** kèm quy tắc **Direct Answer Alignment** (đáp án ngắn trả lời trực diện loại thực thể câu hỏi); kết hợp **Qwen2.5 4-bit QLoRA (Unsloth)** + **Hybrid Search**. |
| **LIMA / AlpaGasus / DEITA** | NeurIPS 2023 / ICLR 2024 | Lọc nhiễu nghiêm ngặt, cân bằng đa dạng có bảo vệ độ phủ (*Coverage-Protected Pruning*) và kiểm định mẫu nhỏ bởi con người (*Human Spot-Check*). |
| **ViLexNorm / VlogQA / CSConDa-EduCoQA / Zalo Legal** | EACL 2024 (`arXiv:2401.16403`), ACL Anthology | Chuẩn hóa chính tả nhẹ Dual-View (`question_raw` + `question` giữ nguyên khẩu ngữ), mô phỏng 6 đặc trưng khẩu ngữ đời thường tiếng Việt và bơm có kiểm soát nhiễu bề mặt ViLexNorm trên 12% tập train. |

---

## 2. Kiến trúc Tổng thể 2 Pipeline

```mermaid
flowchart TB
    subgraph P1["PIPELINE I: DATA ENGINEERING & HUMAN-CENTRIC DATASET CREATION (ĐÃ XONG 100%)"]
        direction LR
        S1["Stage 1: Crawl ELT<br/>crawl.py<br/>11 Luật | 2.614 Điều"] --> S2["Stage 2: Structural Chunk<br/>chunk.py<br/>5.501 Chunks"]
        S2 --> S3["Stage 3: Schema Extract<br/>extract_schema.py<br/>legal_kb.jsonl"]
        S3 --> S4["Stage 4: QA Gen & 100% Coverage<br/>generate_qa.py + curate_qa.py<br/>6.519 Q&A | 0% Leakage"]
        S4 --> S5["Stage 5: Human-Centric Upgrade<br/>Human Kit + Forms + Multi-Hop<br/>ViLexNorm + Spot-Check + Polish<br/>Dataset v2.1 (6.997 Samples)"]
    end

    subgraph P2["PIPELINE II: HYBRID RAG, RAFT QLORA TRAINING & EVALUATION"]
        direction LR
        S6["Stage 6: Hybrid Retrieval<br/>FAISS (bge-m3) + BM25 + RRF<br/>(ĐÃ XONG: R@5 = 96.73%)"] --> S7["Stage 7: RAFT Packing & QLoRA<br/>Qwen2.5-7B-Instruct (Colab Pro)<br/>(Kế tiếp)"]
        S7 --> S8["Stage 8: Multi-Tier Eval & App<br/>evaluate.py + Gradio Web App<br/>(Kế hoạch)"]
        S6 --> S8
    end

    S3 --> S6
    S5 --> S7
    S5 --> S8
```

---

## 3. PIPELINE I — Data Engineering & Human-Centric Dataset Creation (Stage 1 → 5) `[ĐÃ HOÀN THÀNH]`

### Tóm tắt 5 Giai đoạn Xây dựng Dữ liệu

| Stage | Module triển khai | Đầu ra chính thức | Kết quả kiểm định & Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Stage 1: Crawl ELT** | `src/data/crawl.py` | `luat_clean_docx/*/*.docx` (11 văn bản, 2.614 Điều) | Lấy từ `th1nhng0/vietnamese-legal-documents` (`vbpl.vn`), metadata-first tránh sai `ItemID` và tránh WAF 403; cập nhật luật mới 2024–2025 (NĐ `168/2024/NĐ-CP`, Luật TTATGTĐB `36/2024/QH15`, Luật Đầu tư `143/2025/QH15`, Luật Phòng bệnh `114/2025/QH15`). |
| **Stage 2: Structural Chunking** | `src/data/chunk.py` | `luat_chunks/all_chunks.jsonl` (**5.501 chunks**) | Cắt theo cây `Phần → Chương → Mục → Điều → Khoản` (`strategy=hybrid`, `max_dieu_chars=1200`), gắn contextual header, không cắt đứt câu/điều luật. |
| **Stage 3: LLM Structuring** | `src/data/extract_schema.py` | `data/structured/legal_kb.jsonl` (**5.501 bản ghi**) | Gemini Structured Outputs (`temperature=0.0`, `batch_size=6`), trích xuất `action_summary`, `status`, `has_penalty`, `fine_range` (536), `prison_range` (670), `additional_penalty`, `keywords`. |
| **Stage 4: QA Gen & 100% Article Coverage** | `src/data/generate_qa.py`, `src/data/curate_qa.py` | Bộ Q&A cơ sở v1.0 (**6.519 mẫu**) | Stratified Sampling + Multi-Style ALQAC/IRAC/RAFT + 4 pha tinh lọc DEITA có Coverage Guard + `--retry-uncovered` đạt **100% độ phủ `2.614/2.614 Điều`**, **0% leakage** (Group Split 90/10 theo `(so_hieu, dieu_so)`). |
| **Stage 5: Human-Centric Upgrade & Polishing** | `prepare_human_kit.py`, `generate_gforms_script.py`, `upgrade_dataset.py`, `humanize_dataset.py`, `build_spot_check_ui.py`, `polish_answers.py`, `export_hf_dataset.py` | **Dataset v2.1 (`6.997` mẫu):** `train.jsonl` (6.243), `test.jsonl` (687), `test_real_queries.jsonl` (26), `test_multihop.jsonl` (41), `qa_stats.json` | 5 bước chuẩn hóa chuyên sâu: **(1)** Thu **67 câu thật từ 6 cộng tác viên** qua 7 gói Google Forms 1-Link Router (`overlap = 49,8%`); **(2)** ViLexNorm Dual-View Triage (57 QA + 10 `style_exemplars_only`), Few-Shot Low-Overlap `< 55%` & **326 mẫu Multi-Hop**; **(3)** Chuyển giọng hàng loạt với **Per-Article Balanced Guard** (**27,45%** train human-style, 100% Điều giữ $\ge 1$ câu chuẩn mực) + **12% ViLexNorm noise** trên train; **(4)** Chấm tay 50 mẫu qua `spot_check_50_viewer.html` (**94% Pass+Minor**); **(5)** Vá dứt điểm **4 lỗi hệ thống phần trả lời** (`0` short_answer rỗng, `0` rác `. 1`, `0` gãy dòng tiêu đề, giảm `90,9%` lỗi `statute_lookup`). |

> Tài liệu chi tiết của Pipeline I: [`qa_prompt_spec.md`](./qa_prompt_spec.md), [`qa_data_generation_guide.md`](./qa_data_generation_guide.md), [`phase4_qa_evaluation_report.md`](./phase4_qa_evaluation_report.md), [`dataset_upgrade_roadmap.md`](./dataset_upgrade_roadmap.md) và [`human_centric_dataset_upgrade.md`](./human_centric_dataset_upgrade.md).

---

## 4. PIPELINE II — Hybrid RAG, RAFT QLoRA Training & Evaluation (Stage 6 → 8)

### Stage 6: Hệ thống Truy xuất Lai (`src/retrieval/` & `notebooks/encode_bge_m3_colab.ipynb`) — `[ĐÃ HOÀN THÀNH]`

* **Công cụ & Kiến trúc:**
  * Dense Embedding: `BAAI/bge-m3` (`dim=1024`, `normalize_embeddings=True`) + `faiss-cpu` (`IndexFlatIP` — exact Cosine Similarity).
  * Lexical Search: `rank_bm25` (`BM25Okapi`) kèm tokenizer pháp lý tiếng Việt (`src/retrieval/text_utils.py`) giữ nguyên số hiệu văn bản (`168/2024/nđ-cp`), cụm `điều_<số>` và số tiền có dấu chấm (`18.000.000`).
  * Văn bản đánh chỉ mục (`index_text`) đã chuẩn hóa 100% `law_name` có dấu theo `LAW_CANONICAL_NAMES`:
    ```text
    {law_name} | {article_number} | {action_summary} | Từ khóa: {keywords} | {raw_text}
    ```
  * **Phân bổ hạ tầng:** Batch encode `BAAI/bge-m3` chạy trên **Colab Pro** (`notebooks/encode_bge_m3_colab.ipynb`, ~2–3 phút → xuất `kb_embeddings.npy`, `test_query_embeddings.npy`, `train_query_embeddings.npy`), sau đó dựng `faiss.index` (`--from-embeddings`), `bm25.pkl` và chạy RRF trên **máy cá nhân (CPU)**.
* **Gộp hạng Reciprocal Rank Fusion (RRF, $k = 60$):**
  $$\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{FAISS}}(d)} + \frac{1}{60 + \text{rank}_{\text{BM25}}(d)}$$
  Lấy Top-10 từ FAISS + Top-10 từ BM25, hợp nhất khử trùng và trả về **Top-5 điều luật liên quan nhất**.
* **Kết quả nghiệm thu cổng kiểm định (`Chunk Recall@5 >= 85%`) — `[PASS]`:**

  | Phương pháp (`test.jsonl` v1.0, `n=672`) | Chunk R@1 | Chunk R@3 | **Chunk R@5** | Chunk R@10 | Chunk MRR@5 | Article R@5 | Latency (CPU) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `BM25-only` (`BM25Okapi`) | 71,88% | 89,58% | **93,90%** | 96,73% | 0.8101 | 95,83% | 18,96 ms |
  | `Dense-only` (`BAAI/bge-m3` FAISS) | 73,21% | 90,62% | **94,79%** | 97,62% | 0.8230 | 95,98% | 1,54 ms |
  | **`Hybrid RRF (k=60)`** | **76,93%** | **93,15%** | **96,73%** | **98,21%** | **0.8531** | **97,32%** | 20,53 ms |

  *(Kiểm chứng baseline BM25 trên 3 tập test v2.1: `test.jsonl` (687) = `91,56%`; `test_real_queries.jsonl` (26 câu thật) = `69,23%` Any-Hit / `61,54%` Full-Evidence; `test_multihop.jsonl` (41 câu đa điều luật) = `80,49%` Any-Hit / `21,95%` Full-Evidence).*

---

### Stage 7: Đóng gói RAFT & QLoRA Fine-tuning trên Colab Pro (`notebooks/train_qwen_colab.ipynb`) — `[KẾ TIẾP]`

* **Môi trường:** Máy cá nhân (CPU) cho khâu đóng gói `train_raft.jsonl` (tận dụng `faiss.index` + `bm25.pkl` + `train_query_embeddings.npy`) → **Google Colab Pro (GPU T4 / L4 / A100)** cho Fine-tuning QLoRA (tự động chọn `bf16` trên L4/A100 hoặc `fp16` trên T4, lưu checkpoint định kỳ vào Google Drive, chạy smoke-test trước khi train toàn tập).
* **Model nền:** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`.
* **Đóng gói dữ liệu chuẩn RAFT (`data/dataset/train_raft.jsonl` từ `6.243` mẫu `train.jsonl` v2.1):**
  * **$P = 85\text{–}90\%$ mẫu (Oracle + Hard-Negative Distractors):** Dùng `retriever.py` lấy các chunk nhiễu giống thật nhất trộn ngẫu nhiên vị trí với các chunk Oracle (`evidence_chunk_ids` — hỗ trợ cả 1 Oracle cho `single_hop` và 2 Oracle cho `multi_hop`, tổng 5 chunks ngữ cảnh).
  * **$(1 - P) = 10\text{–}15\%$ mẫu (Distractors Only — Abstention):** Cố tình loại toàn bộ chunk Oracle ra khỏi Top-5, chỉ giữ 5 chunk nhiễu và gán câu trả lời mẫu từ chối: *"Hiện tại cơ sở dữ liệu pháp luật được cung cấp chưa có thông tin đầy đủ để kết luận chính xác câu hỏi này..."* để triệt tiêu ảo giác số phạt tiền / năm tù.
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
  * Training: `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4` (effective batch = 8), `learning_rate = 2e-4`, `lr_scheduler_type = "cosine"`, `warmup_ratio = 0.05`, `num_train_epochs = 2`, `bf16` (L4/A100) hoặc `fp16` (T4), `optim = "adamw_8bit"`.
* **Lưu trữ:** Đẩy LoRA Adapter (~100–160 MB) lên Hugging Face Hub hoặc Google Drive (`models/qwen2.5-7b-legal-lora/`).

---

### Stage 8: Đánh giá Đa tầng & Demo Web (`src/eval/evaluate.py` & `app.py`) — `[KẾ HOẠCH]`

#### 8.1. Đánh giá tách bạch 2 tầng trên bộ test v2.1 (chuẩn LegalBench-RAG & ALQAC)
1. **Tầng Retrieval** (đo riêng trên cả 3 tập: `test.jsonl` 687, `test_real_queries.jsonl` 26 gồm cả `question_raw` có typo, `test_multihop.jsonl` 41):
   * `Chunk Recall@5`, `Article Recall@5`, `Full-Evidence Recall@5` (cho Multi-Hop) và `MRR@5`.
2. **Tầng Generation** (batch inference trên Colab Pro → xuất JSONL về máy cá nhân chấm điểm bằng `src/eval/evaluate.py`):
   * **Yes/No Accuracy & Macro-F1** (so khớp `short_answer` `"Có"`/`"Không"` chuẩn ALQAC Task 2).
   * **Citation Accuracy:** Kiểm tra trích dẫn đúng `article_number` (đủ cả 2 Điều với Multi-Hop) và `law_name`.
   * **Numeric Factuality:** So khớp tự động con số tiền phạt (`đồng`, `triệu đồng`) và thời hạn tù (`tháng`, `năm`) với `legal_kb.jsonl` gốc.
   * **Abstention Rate:** Kiểm tra trên 30 câu hỏi ngoài phạm vi 11 bộ luật (`abstention_template.csv`) xem model có từ chối trung thực thay vì bịa đặt không.

#### 8.2. Giao diện Demo Web (`app.py` bằng Gradio — chạy CPU trên máy cá nhân)
* **Cột trái:** Khung chat + bộ lọc tùy chọn theo lĩnh vực (`giao_thong`, `hinh_su_dan_su`, `kinh_te`, `y_te`).
* **Cột phải:** Câu trả lời 3 phần chuẩn IRAC **kèm bảng Metadata trích xuất trực tiếp từ Top-5 `legal_kb.jsonl`** (Tên luật, Điều/Khoản, Mức phạt tiền, Mức phạt tù, Hình phạt bổ sung).
* **Chế độ suy luận:** Hỗ trợ LoRA model đã train (Colab/vLLM) và chế độ fallback gọi Gemini API từ `.env` khi demo trên laptop không bật GPU Colab.
