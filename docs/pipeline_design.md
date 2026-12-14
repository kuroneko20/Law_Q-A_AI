# Thiết kế Kiến trúc 2 Pipeline End-to-End: Vietnam Legal AI (Hybrid RAG + RAFT QLoRA)

Tài liệu này mô tả bản thiết kế kỹ thuật đầy đủ của dự án **Trợ lý Pháp lý AI Việt Nam**, được tổ chức rạch ròi thành **2 Pipeline độc lập** tối ưu cho **máy cá nhân (CPU)** kết hợp **Google Colab Pro (GPU T4 / L4 / A100)**, bám sát phương pháp luận từ các công trình nghiên cứu Legal NLP và Vietnamese Colloquial NLP đã công bố chính thức:

1. **PIPELINE I — Data Engineering & Human-Centric Dataset Creation (Stage 1 → Stage 5):** `[ĐÃ HOÀN THÀNH 100%]` — Xây dựng kho tri thức pháp lý 5.501 chunks và bộ dữ liệu Q&A **v2.1** gồm **6.997 mẫu** (`train`: 6.243, `test`: 687, `test_real_queries`: 26, `test_multihop`: 41), đạt **100% độ phủ 2.614 Điều**, **0% leakage**, **100% IRAC & Numeric Grounding**, tích hợp **Human-in-the-Loop**, **Multi-Hop**, **ViLexNorm** và **Human Spot-Check (50 mẫu)**.
2. **PIPELINE II — Hybrid RAG, RAFT QLoRA Training & Evaluation (Stage 6 → Stage 8):** `[ĐÃ HOÀN THÀNH 100%]` — Hệ thống truy xuất lai (`BAAI/bge-m3` FAISS + `BM25` + `RRF`), đóng gói ngữ cảnh `RAFT`, tinh chỉnh `Qwen2.5-7B-Instruct` QLoRA trên Colab Pro L4 (`best eval_loss = 0.2220`), đánh giá đối chứng `Base vs RAFT` trên 810 mẫu (`bf16` gốc + LoRA PEFT, `100%` IRAC, `100%` True Abstention, `+15,16%` Numeric Factuality) và Demo Web `Gradio` (`app.py`).
3. **NÂNG CẤP NGHIÊN CỨU `v3.0` (`v3 Stage 1 → v3 Stage 4`):** `[ĐÃ HOÀN THÀNH 100%]` — Hợp nhất **`Dataset v3.0`** (`train_v3`: **7.387** mẫu, **9 lát cắt test = 1.108 mẫu**, **0% leakage**), bổ sung **Hybrid Human-Likeness Verifier** (`DecisionTreeClassifier` cân bằng `n=501`: CV Acc `86,23%`, AUC `0,8887`), **Sibling-Clause Expansion**, **Calibrated RAFT `10%` Abstention**, huấn luyện QLoRA `v3.0` (`826 steps`, `eval_loss = 0.2476`) và **Ablation Study 3 chiều** (`Base` vs `v2.1` vs `v3.0`).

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

    subgraph P2["PIPELINE II: HYBRID RAG, RAFT QLORA TRAINING & EVALUATION (ĐÃ XONG 100%)"]
        direction LR
        S6["Stage 6: Hybrid Retrieval<br/>FAISS (bge-m3) + BM25 + RRF<br/>(ĐÃ XONG: R@5 = 95.92% v2.1)"] --> S7["Stage 7: RAFT Packing & QLoRA<br/>Qwen2.5-7B-Instruct (Colab L4)<br/>(ĐÃ XONG: eval_loss = 0.2220)"]
        S7 --> S8["Stage 8: Multi-Tier Eval & App<br/>evaluate.py (810) + app.py Gradio<br/>(ĐÃ XONG: 100% Abstention)"]
        S6 --> S8
    end

    subgraph P3["UPGRADE NGHIÊN CỨU v3.0 (TÁCH MẠCH VỚI BASELINE v2.1)"]
        direction LR
        V3A["v3 Stage 1 [ĐÃ XONG]<br/>Crawl HF 740 câu + Decision Tree v3.0<br/>CV Acc 86.23% | Sibling Expansion"] --> V3B["v3 Stage 2 & 3 [ĐÃ XONG]<br/>432 Broad Sanction + 357 Forum + 469 Persona<br/>+ 760 v2.1 Refined → train_v3 (7.387)"]
        V3B --> V3C["v3 Stage 4 [ĐÃ XONG]<br/>Encode 2.257 delta + RAFT 10% (6.600+787)<br/>L4 6h53m (eval_loss=0.2476) | Ablation 1.108"]
    end

    S3 --> S6
    S5 --> S7
    S5 --> S8
    S5 --> V3A
    S6 --> V3A
    S8 --> V3C
```

---

## 3. PIPELINE I — Data Engineering & Human-Centric Dataset Creation (Stage 1 → 5) `[ĐÃ HOÀN THÀNH]`

### Tóm tắt 5 Giai đoạn Xây dựng Dữ liệu

| Stage | Module triển khai | Đầu ra chính thức | Kết quả kiểm định & Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Stage 1: Crawl ELT** | `src/corpus/crawl.py` | `luat_clean_docx/*/*.docx` (11 văn bản, 2.614 Điều) | Lấy từ `th1nhng0/vietnamese-legal-documents` (`vbpl.vn`), metadata-first tránh sai `ItemID` và tránh WAF 403; cập nhật luật mới 2024–2025 (NĐ `168/2024/NĐ-CP`, Luật TTATGTĐB `36/2024/QH15`, Luật Đầu tư `143/2025/QH15`, Luật Phòng bệnh `114/2025/QH15`). |
| **Stage 2: Structural Chunking** | `src/corpus/chunk.py` | `luat_chunks/all_chunks.jsonl` (**5.501 chunks**) | Cắt theo cây `Phần → Chương → Mục → Điều → Khoản` (`strategy=hybrid`, `max_dieu_chars=1200`), gắn contextual header, không cắt đứt câu/điều luật. |
| **Stage 3: LLM Structuring** | `src/corpus/extract_schema.py` | `data/structured/legal_kb.jsonl` (**5.501 bản ghi**) | Gemini Structured Outputs (`temperature=0.0`, `batch_size=6`), trích xuất `action_summary`, `status`, `has_penalty`, `fine_range` (536), `prison_range` (670), `additional_penalty`, `keywords`. |
| **Stage 4: QA Gen & 100% Article Coverage** | `src/qa/generate_qa.py`, `src/qa/curate_qa.py` | Bộ Q&A cơ sở v1.0 (**6.519 mẫu**) | Stratified Sampling + Multi-Style ALQAC/IRAC/RAFT + 4 pha tinh lọc DEITA có Coverage Guard + `--retry-uncovered` đạt **100% độ phủ `2.614/2.614 Điều`**, **0% leakage** (Group Split 90/10 theo `(so_hieu, dieu_so)`). |
| **Stage 5: Human-Centric Upgrade & Polishing** | `src/curation/*` (`prepare_human_kit`, `generate_gforms_script`, `upgrade_dataset`, `humanize_dataset`, `build_spot_check_ui`, `polish_answers`, `export_hf_dataset`) | **Dataset v2.1 (`6.997` mẫu):** `train.jsonl` (6.243), `test.jsonl` (687), `test_real_queries.jsonl` (26), `test_multihop.jsonl` (41), `qa_stats.json` | 5 bước chuẩn hóa chuyên sâu: **(1)** Thu **67 câu thật từ 6 cộng tác viên** qua 7 gói Google Forms 1-Link Router (`overlap = 49,8%`); **(2)** ViLexNorm Dual-View Triage (57 QA + 10 `style_exemplars_only`), Few-Shot Low-Overlap `< 55%` & **326 mẫu Multi-Hop**; **(3)** Chuyển giọng hàng loạt với **Per-Article Balanced Guard** (**27,45%** train human-style, 100% Điều giữ $\ge 1$ câu chuẩn mực) + **12% ViLexNorm noise** trên train; **(4)** Chấm tay 50 mẫu qua `spot_check_50_viewer.html` (**94% Pass+Minor**); **(5)** Vá dứt điểm **4 lỗi hệ thống phần trả lời** (`0` short_answer rỗng, `0` rác `. 1`, `0` gãy dòng tiêu đề, giảm `90,9%` lỗi `statute_lookup`). |

> Tài liệu chi tiết của Pipeline I (`v2.1`): [`specs/qa_prompt_spec.md`](./specs/qa_prompt_spec.md), [`specs/qa_data_generation_guide.md`](./specs/qa_data_generation_guide.md), [`reports/v21/stage4_qa_evaluation.md`](./reports/v21/stage4_qa_evaluation.md) và [`reports/v21/stage5_human_centric_dataset.md`](./reports/v21/stage5_human_centric_dataset.md).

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
  * **Phân bổ hạ tầng:** Batch encode `BAAI/bge-m3` chạy trên **Colab Pro** (`notebooks/encode_bge_m3_colab.ipynb` — chỉ mất ~30 giây khi `ENCODE_KB = False` để encode toàn bộ 5 mảng query v2.1: `train` 6.243, `test` 687, `test_real` clean & raw 26, `test_multihop` 41), sau đó dựng `faiss.index` (`--from-embeddings`), `bm25.pkl` và chạy `--eval-v2-suite` trên **máy cá nhân (CPU)**.
* **Gộp hạng Reciprocal Rank Fusion (RRF, $k = 60$):**
  $$\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{FAISS}}(d)} + \frac{1}{60 + \text{rank}_{\text{BM25}}(d)}$$
  Lấy Top-10 từ FAISS + Top-10 từ BM25, hợp nhất khử trùng và trả về **Top-5 điều luật liên quan nhất**.
* **Kết quả nghiệm thu cổng kiểm định (`Chunk Recall@5 >= 85%`) trên trọn bộ 4 lát cắt Dataset v2.1 (`retrieval_eval_report_v2.json`) — `[PASS]`:**

  | Lát cắt đánh giá (v2.1) | Phương pháp | R@1 | Any-Hit@5 | Full-Ev@5 | Ev-Recall@5 | Full-Ev@10 | MRR@5 | Article R@5 | Latency |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **`test`** *(n=687, Gate ≥ 85%)* | `BM25-only` | 67,83% | 91,56% | 91,56% | 91,56% | 95,20% | 0.7750 | 93,60% | 16,45 ms |
  | | `Dense` (`bge-m3`) | 71,47% | 94,03% | 94,03% | 94,03% | 97,09% | 0.8096 | 95,20% | 1,39 ms |
  | | **`Hybrid RRF (k=60)`** | **74,38%** | **95,92%** | **95,92%** | **95,92%** | **98,11%** | **0.8337** | **96,65%** | 17,11 ms |
  | **`test_real_queries_clean`** *(n=26)* | `BM25-only` | 26,92% | 69,23% | 61,54% | 65,38% | 76,92% | 0.4404 | 76,92% | 18,40 ms |
  | | `Dense` (`bge-m3`) | **53,85%** | 80,77% | **76,92%** | 78,85% | 84,62% | **0.6603** | **88,46%** | 1,40 ms |
  | | **`Hybrid RRF (k=60)`** | 50,00% | **84,62%** | **76,92%** | **80,77%** | **88,46%** | 0.6218 | **88,46%** | 21,84 ms |
  | **`test_real_queries_raw`** *(n=26, typo)* | `BM25-only` | 26,92% | 69,23% | 61,54% | 65,38% | 76,92% | 0.4404 | 76,92% | 18,66 ms |
  | | `Dense` (`bge-m3`) | **57,69%** | 80,77% | **76,92%** | 78,85% | 84,62% | **0.6795** | **88,46%** | 1,40 ms |
  | | **`Hybrid RRF (k=60)`** | 53,85% | **84,62%** | **76,92%** | **80,77%** | **88,46%** | 0.6410 | **88,46%** | 21,60 ms |
  | **`test_multihop`** *(n=41, đa điều luật)* | `BM25-only` | 56,10% | 80,49% | 21,95% | 51,22% | 36,59% | 0.6606 | **87,80%** | 22,81 ms |
  | | **`Dense` (`bge-m3`)** | **63,41%** | **82,93%** | **46,34%** | **64,63%** | **63,41%** | **0.7069** | 85,37% | 1,49 ms |
  | | `Hybrid RRF (k=60)` | 58,54% | **82,93%** | 36,59% | 59,76% | 58,54% | 0.6870 | **87,80%** | 30,25 ms |

  * **Nhận định kỹ thuật Stage 6:** Hybrid RRF 1:1 thắng tuyệt đối trên `test` (`95,92%`) và kéo mạnh `test_real_queries` từ `69,23%` (BM25) lên `84,62%` (`Article R@5 = 88,46%`). Riêng trên `test_multihop`, `Dense` vượt `Hybrid RRF 1:1` ở `Full-Ev@5` (`46,34%` vs `36,59%`) do BM25 dễ lệch về một vế của câu ghép — ghi nhận làm cơ sở tối ưu Weighted RRF / Reranker sau này. Toàn bộ `train_query_embeddings.npy` (`6.243 × 1024`, chuẩn L2 = `1.0`) đã sẵn sàng cho Stage 7.

---

### Stage 7: Đóng gói RAFT & QLoRA Fine-tuning trên Colab Pro (`src/training/` & `notebooks/train_qwen_colab.ipynb`) — `[ĐÃ HOÀN THÀNH]`

> Bản thiết kế chi tiết xem tại [`specs/stage7_raft_qlora_plan.md`](./specs/stage7_raft_qlora_plan.md); bảng đối chiếu thực đo & 4 ca nghiệm thu Base vs RAFT xem tại [`reports/v21/stage7_training_report.md`](./reports/v21/stage7_training_report.md).

* **Môi trường:** Máy cá nhân (CPU) cho khâu đóng gói `train_raft.jsonl` (tận dụng `faiss.index` + `bm25.pkl` + `train_query_embeddings.npy`) → **Google Colab Pro (GPU T4 / L4 / A100)** cho Fine-tuning QLoRA (tự động chọn `bf16` trên L4/A100 hoặc `fp16` trên T4, lưu checkpoint định kỳ vào Google Drive, chạy smoke-test trước khi train toàn tập).
* **Model nền:** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`.
* **Đóng gói dữ liệu chuẩn RAFT (`data/dataset/train_raft.jsonl` + `val_raft.jsonl` 95/5 Group Split từ `6.243` mẫu `train.jsonl` v2.1):**
  * **$P = 84\%$ mẫu (Oracle + Hard-Negative Distractors):** Dùng `retriever.py` lấy các chunk nhiễu giống thật nhất trộn ngẫu nhiên vị trí với các chunk Oracle (`evidence_chunk_ids` — hỗ trợ cả 1 Oracle cho `single_hop` và 2 Oracle cho `multi_hop`, tổng 5 chunks ngữ cảnh), kết hợp **Metadata Dropout 25%** và ngưỡng cắt chung `2.500` ký tự để tránh *Spurious Evidence-Rendering Gate*.
  * **$(1 - P) = 16\%$ mẫu (Distractors Only — Abstention):** Cố tình loại **toàn bộ chunk cùng Điều `(so_hieu, dieu_so)`** của Oracle khỏi Top-25, chọn 5 chunk nhiễu khác Điều và gán 5 biến thể câu trả lời từ chối chuẩn 3 phần IRAC để chống *Answer Bias* mà không gây *Over-Refusal*.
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
  * Training: `effective_batch_size = 16` (`L4: bs=2, accum=8`; `A100: bs=4, accum=4`; `T4: bs=1, accum=16`), `learning_rate = 1e-4`, `lr_scheduler_type = "cosine"`, `warmup_ratio = 0.05`, `num_train_epochs = 2`, **`train_on_responses_only`**, `bf16` (L4/A100) hoặc `fp16` (T4), `optim = "adamw_8bit"`, kèm đối chứng **Base Qwen2.5 (`disable_adapter()`) vs RAFT QLoRA**.
* **Kết quả nghiệm thu thực tế trên Colab Pro L4 (`bf16`, 2 epochs = 742 steps, `5 giờ 14 phút 36 giây`):**
  * **Đóng gói RAFT (`pack_raft.py`):** `train_raft.jsonl` (**5.929** mẫu: 4.751 `oracle_single`, 230 `oracle_multihop`, 948 `abstention` = `15,99%`, 24,49% metadata dropout, `100%` phủ 2.222/2.222 Điều train, `0%` mẫu vượt 4096 tokens với `p50=1.546`, `max=3.535`) và `val_raft.jsonl` (**314** mẫu, `0%` rò rỉ Điều).
  * **Hội tụ:** `eval_loss` giảm đơn điệu qua cả 8 mốc đánh giá từ `0.2593` (step 100) xuống **`0.2220`** (step 742); `final train_loss = 0.1746` (`gap = 0.0474 ≤ 0.15`, không overfit); `grad_norm` ổn định tuyệt đối trong `0.338 – 0.677`.
  * **Đối chứng Cell 6 (Base vs RAFT):** RAFT khắc phục triệt để lỗi *Answer Bias* (từ chối 100% chuẩn IRAC ở Ca 3), lỗi lặp vô hạn + xen tiếng Trung Quốc ở Ca 4, và sai mức phạt Multi-Hop ở Ca 2. Ghi nhận 2 điểm cần kiểm chứng ở Stage 8: (1) thử nghiệm suy luận `bfloat16` gốc + LoRA PEFT để khắc phục lỗi vỡ token chữ số năm (`2024 → 224/2022`) xuất hiện ở cả Base & RAFT dưới 4-bit Unsloth inference; (2) đo riêng *Full-Citation* trên 41 câu Multi-Hop.
* **Lưu trữ:** LoRA Adapter (`161,5 MB`, `models/qwen25_7b_legal_raft_lora/` — gitignored) lưu tại Google Drive & local; đồ thị hội tụ lưu tại [`docs/assets/stage7_loss_curve.png`](./assets/stage7_loss_curve.png).

---

### Stage 8: Đánh giá Đa tầng & Demo Web (`src/eval/` & `app.py`) — `[ĐÃ HOÀN THÀNH]`

> Báo cáo định lượng đầy đủ & phân tích lỗi xem tại [`reports/v21/stage8_evaluation_report.md`](./reports/v21/stage8_evaluation_report.md).

#### 8.1. Đánh giá tách bạch 2 tầng trên 810 mẫu đóng băng (`bf16` gốc + PEFT LoRA)
* **Đóng gói đầu vào (`src/eval/prepare_eval_inputs.py`):** Truy xuất Top-5 thực tế qua `HybridRetriever` cho 5 lát cắt (`test` 687, `test_real_clean` 26, `test_real_raw` 26, `test_multihop` 41, `test_abstention` 30 câu ngoài 11 bộ luật từ `abstention_template.csv`).
* **Batch Inference đối chứng (`notebooks/eval_qwen_colab.ipynb`):** Nạp `Qwen/Qwen2.5-7B-Instruct` bản **`bfloat16` gốc** + gắn LoRA Adapter qua `peft.PeftModel` chuẩn, chạy toàn bộ 810 câu cho cả **RAFT QLoRA** lẫn **Base Qwen2.5 (`disable_adapter()`)**.
* **Kết quả nghiệm thu thực tế (`src/eval/evaluate.py`):**
  * **Xóa sạch lỗi lượng tử hóa 4-bit:** `0 / 810` Year Glitch (`0,00%`), `0 / 810` ký tự CJK/lặp vô hạn, **`100,00%`** tuân thủ 3 phần IRAC.
  * **RAFT QLoRA vs Base trên `test` (`full_hit`, n=659):** Yes/No Macro-F1 **`89,47%`** vs `79,46%` (**`+10,01%`**), Numeric Factuality **`85,61%`** vs `70,45%` (**`+15,16%`**), Exact Statute+Year **`89,38%`** vs `91,35%`, False Refusal `5,31%`.
  * **True Abstention (`test_abstention`, n=30):** RAFT đạt **`100,00%`** (`30/30`) vs Base **`50,00%`** (`15/30`, **`+50,00%`**); trên `43` ca Retrieval Miss, RAFT từ chối được `30,23%` trong khi Base bịa `100%`.
  * **Điểm yếu ghi nhận trung thực (Future Work v2.2):** Trên `test_real` (`20` câu khẩu ngữ `full_hit`), RAFT bị Over-Refusal `40,00%` (`8/20`) do đánh đổi từ tỷ lệ `16%` Abstention trong tập train.

#### 8.2. Giao diện Demo Web 2 cột (`app.py` bằng Gradio — chạy CPU trên máy cá nhân)
* **Banner Phạm vi Minh bạch:** Hiển thị rõ danh sách **11 văn bản luật được hỗ trợ** (theo 4 lĩnh vực) và cảnh báo các lĩnh vực chưa phủ (Đất đai, Lao động, Hôn nhân, Thuế, BHXH...).
* **Cột trái:** Khung đặt câu hỏi + bộ lọc lĩnh vực + 4 câu hỏi mẫu (gồm cả 1 ca ngoài phạm vi) + Accordion Cài đặt nâng cao thu gọn.
* **Cột phải:** Câu trả lời chuẩn 3 phần IRAC (có cảnh báo khi Abstention), **bảng Metadata chế tài trích trực tiếp từ Top-5 `docstore.jsonl`**, và Accordion xem nguyên văn `raw_text` đối chiếu.
* **3 chế độ suy luận:** `Gemini API` (`.env`, chạy ngay trên laptop CPU), `Colab / OpenAI-Compatible Endpoint` (nối tới `Qwen2.5-7B RAFT LoRA`), và `Chỉ truy xuất` (100% offline).

---

## 5. NÂNG CẤP NGHIÊN CỨU v3.0 (`v3 Stage 1 → v3 Stage 4` `[ĐÃ HOÀN THÀNH]`)

> Bản thiết kế đối chứng chi tiết Baseline Gốc (`v2.1`) vs Baseline Update (`v3.0`) xem tại [`v3_research_plan_and_baseline.md`](./v3_research_plan_and_baseline.md).

### 5.1. `v3 Stage 1` — Crawl Công khai, Decision Tree Verifier & Sibling-Clause Expansion `[ĐÃ HOÀN THÀNH]`
* **Thu thập nguồn công khai (`src/v3_upgrade/crawl_public_queries.py`):** Tải và làm sạch Unicode NFC + ẩn danh PII + Anti-SEO từ 3 bộ dữ liệu mở trên Hugging Face Hub (`phamson02/tuvanphapluat`: **440** câu gồm 365 in-scope + 75 OOS; `GreenNode/zalo-ai-legal-text-retrieval-vn`: **180** câu; `another-symato/VMTEB-ALQAC-retrieval`: **120** câu) — tổng **740** câu sạch, `0` trùng lặp với `v2.1`.
* **Hybrid Human-Likeness Verifier (`src/v3_upgrade/human_likeness_verifier.py`):** Bộ phân loại 2 tầng gồm **Decision Tree (`max_depth=4`, 8 đặc trưng định lượng)** + **LLM Critic Agent**. Trên tập cân bằng **`v3.0` (`n = 501`: 167 người thật vs 334 AI/hình thức)**, kiểm định 5-Fold Stratified CV đạt **`Accuracy = 86,23%`**, **`Precision = 82,67%`**, **`Recall = 74,25%`**, **`F1 = 0,7823`**, **`ROC-AUC = 0,8887`**; xuất 2 biểu đồ [`human_verifier_decision_tree.png`](./assets/human_verifier_decision_tree.png) và [`human_verifier_feature_importance.png`](./assets/human_verifier_feature_importance.png).
* **Sibling-Clause Expansion (`src/retrieval/retriever.py`):** Bổ sung `expand_siblings=True` và `is_broad_sanction_query()` tương thích ngược, tự động mở rộng toàn bộ các Khoản chế tài cùng Điều từ Top-1 khi gặp câu hỏi khái quát hậu quả mà không làm thay đổi thứ tự Top-5 gốc.

### 5.2. `v3 Stage 2` — Câu hỏi Khái quát Toàn Điều & Gán nhãn Công khai / OOD `[ĐÃ HOÀN THÀNH]`
* **`src/v3_upgrade/generate_broad_sanctions.py`:** Hoàn thiện **`432 / 432` Điều chế tài (100%)** (`broad_sanction_train`: **386**, `broad_sanction_test`: **46** — gồm `383` mẫu Gemini và `49` mẫu `agent-curated-v3` gắn nhãn minh bạch), đạt **100% IRAC 3 phần**, **100% Numeric Grounding**, **0% rò rỉ Điều**.
* **`src/v3_upgrade/label_public_queries.py`:** Triage toàn bộ **`654 / 654`** ứng viên công khai từ `v3 Stage 1` qua Hybrid Retrieval + Gemini 2024–2025 → xuất `public_scenario_train.jsonl` (**46** mẫu), `public_scenario_test.jsonl` (**6** mẫu), `test_ood_external.jsonl` (**92** mẫu: 67 ALQAC + 25 Zalo Legal), và `test_abstention_v3.jsonl` (**100** mẫu cân bằng đa lĩnh vực OOS).

### 5.3. `v3 Stage 3` — Mở rộng Tình huống, Tinh lọc `v2.1` & Hợp nhất `Dataset v3.0` `[ĐÃ HOÀN THÀNH]`
* **`src/v3_upgrade/mine_forum_scenarios.py`:** Quét `179.458` câu `phamson02/tuvanphapluat` với lọc 2 tầng (mở rộng `10–100` từ, loại OOS/SEO, BM25 + trần `<= 2` câu/Điều) trên `900` ứng viên (`563` Điều) → **`357`** mẫu thật 100% (`forum_scenario_train`: **322**, `forum_scenario_test`: **35**, `mean_p_human = 0,7210`, **0% leakage**).
* **`src/v3_upgrade/generate_persona_scenarios.py`:** Chọn `500` Điều trọng điểm theo **6 vai diễn đời thực**, sinh **`469`** tình huống kể chuyện đa tình tiết (`persona_scenario_train`: **420**, `persona_scenario_test`: **49**, **`mean_p_human = 0,9417`**, **`243`** mẫu luật mới 2023–2025, **0% leakage**).
* **`src/v3_upgrade/refine_v21_mechanical_queries.py`:** Chọn `1.012` câu máy móc/lộ luật trong `v2.1` (`881` synthetic `overlap >= 0,85`, `131` lộ số Điều/NĐ, `8` hành chính), viết lại riêng trường `question` (giữ 100% đáp án vàng) qua cổng chống thoái hóa được **`760`** mẫu (`acceptance = 83,33%`, `mean_p_human` tăng **`0,1117 → 0,7053`**).
* **Hợp nhất `Dataset v3.0` (`src/v3_upgrade/merge_dataset_v3.py`):**
  * `data/dataset/v3/train_v3.jsonl`: **`7.387` mẫu** (`2.348` Điều độc lập, **100% IRAC**, **0% rò rỉ Điều**), nâng `mean_p_human` toàn tập train từ **`0,3564 → 0,4635`**, giảm lộ số Điều từ **`2,10% → 0,23%`** và `overlap >= 0,85` từ **`15,17% → 6,97%`**.
  * **9 lát cắt Test (`1.108` mẫu):** `test` (687), `test_real_clean` (26), `test_real_raw` (26), `test_real_public_v3` (41), `test_persona_scenario` (49), `test_multihop` (41), `test_broad_sanction` (46), `test_ood_external` (92), `test_abstention_v3` (100).
  * `v3_new_queries_to_encode.jsonl`: **`2.257`** câu mới & câu viết lại sẵn sàng encode delta trên Colab.

### 5.4. `v3 Stage 4` — Calibrated RAFT (10%), QLoRA `v3.0` & Ablation Study 3 chiều `[ĐÃ HOÀN THÀNH]`
* **Encode & Ghép Embeddings (`notebooks/encode_bge_m3_colab.ipynb`, `src/retrieval/merge_v3_embeddings.py`):** Chế độ `ENCODE_V3_DELTA = True` encode 2.257 câu mới/viết lại trên Colab và căn chỉnh 1-1 với tập embeddings `v2.1`.
* **Calibrated RAFT Packing (`src/training/pack_raft.py --preset v3`):** Đóng gói **`train_raft_v3` (`6.600` mẫu)** và **`val_raft_v3` (`787` mẫu)** với **`10,0%` Abstention** (hạ từ `16%`), `--protect-colloquial-oracle`, `0` truncated docs, và `0%` rò rỉ Điều.
* **Huấn luyện QLoRA `v3.0` (`notebooks/train_qwen_colab.ipynb`, `RUN_VERSION = 'v3'`):** `Qwen2.5-7B-Instruct` 4-bit QLoRA trên Colab L4 (`bf16`, `group_by_length=True`), hoàn tất **`826` steps / `2.0` epochs (`6h 53m 01s`)**, **`eval_loss` giảm đơn điệu `0.2971 → 0.2476`**, lưu tách biệt adapter tại `models/qwen25_7b_legal_raft_v3_lora/`.
* **Đánh giá Ablation 3 chiều (`src/eval/prepare_eval_inputs.py --suite v3`, `notebooks/eval_qwen_colab.ipynb`, `src/eval/evaluate.py`, `src/eval/plot_ablation_v3.py`):** Đo đối chứng `Base` vs `RAFT v2.1` vs `RAFT v3.0` trên **1.108 mẫu (9 lát cắt)**; kết quả chính: **`Broad Sanction Completeness = 86,26%`** (`+28,43%` vs `v2.1`, False Refusal `0%`), **`test` Yes/No F1 = `92,47%`** (`+3,00%`), `test_real_v3_combined` False Refusal giảm từ `45,61% → 19,30%` (`-26,31%`), `test_persona_scenario` đạt `89,47%` Yes/No Acc & `0%` False Refusal, `test_abstention_v3` giữ `94,00%`, và `test_ood_external` Numeric đạt **`88,89%`**. Báo cáo & 4 biểu đồ 300 DPI lưu tại [`reports/v3/v3_ablation_report.md`](./reports/v3/v3_ablation_report.md).
