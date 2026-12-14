# Kế hoạch Triển khai Pipeline II — Stage 7: Đóng gói RAFT & QLoRA Fine-tuning (`Qwen2.5-7B-Instruct`)

Tài liệu này là **Bản Kế hoạch Kỹ thuật Chi tiết** cho **Pipeline II — Stage 7** của dự án **Vietnam Legal AI**, dựa trên khảo sát định lượng trực tiếp trên **Dataset v2.1** (`data/dataset/train.jsonl`: `6.243` mẫu, `2.354` Điều) và chỉ mục **Stage 6** (`data/index/`: `faiss.index`, `bm25.pkl`, `docstore.jsonl`, `train_query_embeddings.npy` kích thước `6.243 × 1024`).

---

## 1. Mục tiêu Stage 7

1. **Đóng gói dữ liệu huấn luyện chuẩn RAFT (100% CPU trên máy cá nhân — 0 tốn GPU):**
   * Xây dựng [src/training/pack_raft.py](../../src/training/pack_raft.py) tận dụng `HybridRetriever` + `train_query_embeddings.npy` đã có sẵn từ Stage 6 để đào **Hard-Negative Distractors** thực tế.
   * Hỗ trợ đầy đủ cả **Single-Hop** (`5.958` mẫu — 1 Oracle + 4 Hard Negatives) và **Multi-Hop** (`285` mẫu — 2 Oracles + 3 Hard Negatives), kết hợp tỷ lệ **Abstention** (**`16%`** Distractors-Only loại sạch cùng Điều luật, điểm cân bằng chống *Answer Bias* & *Over-Refusal* theo *GRAB-RAG / PRISMRAG*) để dạy mô hình **chống ảo giác mức phạt tiền / án tù**.
   * Áp dụng **2 cơ chế chống học mẹo bề mặt (Format-Agnostic RAFT):** (a) ngưỡng cắt chung `2.500` ký tự (chỉ tác động `< 0,4%` chunks) và ưu tiên distractor $\le 2.400$ ký tự để triệt tiêu *Spurious Evidence-Rendering Gate*, và (b) **Metadata Dropout 25%** ép mô hình đọc trực tiếp `raw_text` thay vì lệ thuộc dòng tóm tắt chế tài.
   * Tách nội bộ **`val_raft.jsonl` (~5%) theo Group Split cấp Điều** ngay từ `train.jsonl` để giám sát `eval_loss` chống overfitting, **giữ đóng băng 100% cả 3 tập `test*` cho Stage 8**.
2. **Tinh chỉnh QLoRA `Qwen2.5-7B-Instruct` tối ưu chi phí GPU trên Google Colab Pro:**
   * Xây dựng [notebooks/train_qwen_colab.ipynb](../../notebooks/train_qwen_colab.ipynb) sử dụng **Unsloth 4-bit QLoRA** (`r=16, lora_alpha=32`, đủ 7 lớp linear chuẩn **SaulLM-7B**, `learning_rate=1e-4`, `effective_batch_size=16`, 2 epochs), áp dụng **`train_on_responses_only`** (chỉ tính loss trên phần trả lời `assistant`), chạy **Smoke-Test bắt buộc** trước khi train toàn tập, lưu checkpoint định kỳ + `resume_from_checkpoint` trên Google Drive, và đối chứng trực tiếp **Base Qwen2.5 (`disable_adapter()`) vs RAFT QLoRA**.
   * Xuất **LoRA Adapter** (~150 MB) lưu về Google Drive / Hugging Face Hub, sẵn sàng chạy đánh giá đa tầng ở **Stage 8**.

---

## 2. Khảo sát Định lượng Đầu vào Thực tế (cơ sở thiết kế ngân sách Token)

Kết quả đo trực tiếp trên `data/index/docstore.jsonl` (`5.501` chunks) và `data/dataset/train.jsonl` (`6.243` mẫu):

| Thống kê đầu vào | Giá trị thực tế | Hệ quả thiết kế cho Stage 7 |
| :--- | :--- | :--- |
| **`train.jsonl` v2.1** | `6.243` mẫu (`2.354` Điều): `5.958` single-hop (`1` chunk) · `285` multi-hop (`2` chunks) · `749` ViLexNorm noise | Cần hỗ trợ động `1` hoặc `2` Oracle chunks trong cửa sổ 5 tài liệu; bảo toàn nguyên vẹn 12% nhiễu ViLexNorm để model học bền với văn phong đời thường. |
| **`train_query_embeddings.npy`** | `(6243, 1024)`, `ids_match = True`, L2 norm `= 1.0000` | Không cần chạy lại `BAAI/bge-m3` trên Colab; đào Hard Negatives bằng `HybridRetriever` chạy 100% CPU local trong ~2 phút. |
| **Độ dài `raw_text` (`docstore.jsonl`)** | `p50 = 448` ký tự · `p95 = 1.166` · `p99 = 1.881` · **`max = 8.289`** (`21` chunks > 2.500 ký tự) | **Rủi ro lớn:** Tiếng Việt trên tokenizer Qwen2.5 tốn ~`2,5–3,0` ký tự/token → `4.096` tokens $\approx 10.000\text{–}11.500$ ký tự. Nếu bốc phải distractor dài `8.289` ký tự, phần đáp án cuối chuỗi có nguy cơ bị cắt cụt! |
| **Độ dài `question` & `answer`** | `question`: `p95 = 95`, `max = 178` · `answer`: `p50 = 366`, `p95 = 565`, `max = 1.280` | Áp dụng **Oracle-Protected Context Budget (`max_distractor_chars = 2.500`, `max_context_chars = 8.800`)** và ưu tiên lọc ứng viên distractor $\le 2.400$ ký tự để 100% mẫu lọt gọn trong `max_seq_length = 4096` mà **không cắt xén Oracle** và **không tạo dấu cắt bề mặt phân biệt Oracle với Distractor**. |

---

## 3. Phạm vi Tác động (Files sẽ Tạo mới / Chỉnh sửa sau khi duyệt)

| Trạng thái | Đường dẫn file | Vai trò |
| :---: | :--- | :--- |
| `[TẠO MỚI]` | `src/training/prompt_templates.py` | Định nghĩa **nguồn sự thật duy nhất (Single Source of Truth)** cho System Prompt, hàm format 5 khối tài liệu `[Căn cứ pháp luật]` (hỗ trợ Metadata Dropout 25%) và **5 biến thể** câu trả lời từ chối Abstention chuẩn 3 phần IRAC *(dùng chung 100% giữa Stage 7 Training và Stage 8 Inference/Gradio để tránh Prompt Skew)*. |
| `[TẠO MỚI]` | `src/training/pack_raft.py` | Script chạy CPU local: đọc `train.jsonl` + `train_query_embeddings.npy` + `HybridRetriever` → đào Hard Negatives → đóng gói `data/dataset/train_raft.jsonl` + `data/dataset/val_raft.jsonl` + báo cáo kiểm định `data/dataset/raft_stats.json`. |
| `[TẠO MỚI]` | `notebooks/train_qwen_colab.ipynb` | Notebook Colab Pro (GPU L4 / A100 / T4): cài Unsloth, kiểm tra độ dài token thực tế, chạy Smoke-Test (`15` steps), Fine-tuning QLoRA 2 epochs với `train_on_responses_only`, lưu checkpoint & LoRA Adapter về Google Drive, và test suy luận nhanh trên 3 ca kiểm chứng (Single-Hop, Multi-Hop, Abstention). |
| `[CHỈNH SỬA]` | `.gitignore` | Bổ sung `data/dataset/train_raft.jsonl` và `data/dataset/val_raft.jsonl` vào `.gitignore` (file đóng gói ngữ cảnh ~25–35 MB, tái sinh bất cứ lúc nào từ `train.jsonl` + `pack_raft.py` trong ~2 phút, không làm phình repo Git). |

*(Không thay đổi bất kỳ file nào thuộc Dataset v2.1 `train.jsonl` / `test*.jsonl` hay chỉ mục `data/index/`.)*

---

## 4. Thiết kế Kỹ thuật Chi tiết

### 4.1. Kiến trúc Luồng Dữ liệu Stage 7

```mermaid
flowchart TD
    IN1["data/dataset/train.jsonl (6.243 mẫu v2.1)<br/>+ data/index/train_query_embeddings.npy"] --> SP["Group Split 95/5 theo cấp Điều (so_hieu, dieu_so)<br/>• train_split (~5.930 mẫu)<br/>• val_split (~310 mẫu) — 0% trùng Điều với train & test"]
    IN2["HybridRetriever (Stage 6)<br/>faiss.index + bm25.pkl + docstore.jsonl"] --> MN["Hard-Negative Mining (CPU local ~2 phút)"]
    SP --> MN
    MN -->|"84% Oracle + Hard Negatives"| O1["• Single-hop: 1 Oracle + 4 Hard Negatives<br/>• Multi-hop: 2 Oracles + 3 Hard Negatives<br/>• Shuffle ngẫu nhiên vị trí (seed=42)"]
    MN -->|"16% Abstention (Distractors Only)"| O2["• Loại toàn bộ chunk CÙNG ĐIỀU với Oracle<br/>• Chọn 5 Hard Negatives khác Điều<br/>• 5 biến thể đáp án từ chối chuẩn 3 phần IRAC"]
    O1 --> BG["Format-Agnostic Budget + Metadata Dropout 25%<br/>Ưu tiên distractor <=2400 chars | max_context=8800<br/>-> 0% Spurious Gate & 100% lọt max_seq_length=4096"]
    O2 --> BG
    BG --> OUT["data/dataset/train_raft.jsonl + val_raft.jsonl<br/>(Chuẩn ChatML `messages`: system / user / assistant)<br/>+ data/dataset/raft_stats.json"]
    OUT --> NB["Google Colab Pro (GPU L4 / A100 / T4)<br/>notebooks/train_qwen_colab.ipynb"]
    NB --> SM["Smoke-Test bắt buộc (15 steps, 64 mẫu)<br/>Kiểm tra VRAM, loss mask & 2 ca suy luận"]
    SM --> FT["Full QLoRA Fine-tuning (2 epochs, lr=1e-4, eff_bs=16)<br/>Qwen2.5-7B-Instruct 4-bit | r=16, alpha=32<br/>train_on_responses_only | Drive checkpoints"]
    FT --> AD["Đối chứng Base vs RAFT (disable_adapter)<br/>-> LoRA Adapter (~150 MB) Google Drive / HF Hub"]
```

### 4.2. Chuẩn hóa Prompt & Format Ngữ cảnh (`src/training/prompt_templates.py`)
Để **tránh tuyệt đối lệch định dạng giữa lúc Train (Stage 7) và lúc suy luận/đánh giá (Stage 8)**, cả 2 giai đoạn sẽ gọi chung đúng 1 hàm `format_context_blocks(chunks)` và `build_raft_messages(question, chunks, answer=None)`:

* **System Prompt (ChatML `system`):**
  > Bạn là trợ lý pháp lý AI chuyên về pháp luật Việt Nam. Chỉ sử dụng thông tin trong phần [Căn cứ pháp luật] được cung cấp dưới đây để trả lời chính xác câu hỏi của người dùng theo đúng bố cục 3 phần:
  > **Kết luận:** (trả lời trực diện câu hỏi; với câu hỏi Có/Không bắt đầu bằng "Có" hoặc "Không")
  > **Căn cứ pháp lý:** (trích dẫn chính xác Điều, Khoản, Tên văn bản và số hiệu; nếu câu hỏi cần nhiều điều luật thì trích dẫn đầy đủ các điều liên quan)
  > **Giải thích:** (phân tích áp dụng ngắn gọn, trích dẫn chính xác con số phạt tiền / thời hạn tù từ văn bản gốc)
  > Nếu các tài liệu trong [Căn cứ pháp luật] KHÔNG chứa đủ thông tin để trả lời, hãy trình bày rõ ràng rằng cơ sở dữ liệu hiện tại chưa có đủ căn cứ pháp lý để kết luận, tuyệt đối không tự suy diễn mức phạt tiền, khung án tù hay số điều luật.

* **Format từng khối tài liệu trong `user` (gọn token hơn JSON thô ~35%, giữ 100% thông tin pháp lý thiết yếu):**
  ```text
  ### Căn cứ pháp luật:
  [Tài liệu 1]
  Văn bản: Nghị định 168/2024/NĐ-CP | Điều 6, Khoản 9
  Chế tài trích xuất: Phạt tiền: 18.000.000 - 20.000.000 đồng | Hình phạt bổ sung: Trừ 04 điểm giấy phép lái xe
  Nội dung: <raw_text>

  [Tài liệu 2]
  ...

  ### Câu hỏi của người dùng:
  {question}
  ```
  *(Dòng `Chế tài trích xuất:` chỉ hiển thị khi chunk có ít nhất 1 trong 3 trường `fine_range` / `prison_range` / `additional_penalty`; đồng thời khi đóng gói tập train áp dụng **Metadata Dropout 25%** — 25% mẫu chỉ đưa `Văn bản + Nội dung gốc` để ép mô hình đọc sâu `raw_text`, tránh lệ thuộc vào metadata trích xuất sẵn theo khuyến nghị từ phân tích lỗi DISC-LawLLM.)*

### 4.3. Thuật toán Đóng gói RAFT (`src/training/pack_raft.py`)
1. **Tách nội bộ `train_raft` / `val_raft` (95% / 5%, Group Split theo `(so_hieu, dieu_so)`):**
   * Đọc `data/dataset/train.jsonl` (`6.243` mẫu) và `data/index/train_query_embeddings.npy` (khớp kiểm tra `train_qa_ids.json`).
   * Chia nhóm theo cụm Điều `(so_hieu, dieu_so)` (ưu tiên tách phân tầng theo `linh_vuc` & giữ cả mẫu `single_hop`, `multi_hop`, `human_style` trong `val_raft.jsonl`) → `train_raft`: ~**5.930** mẫu, `val_raft`: ~**310** mẫu, **0% trùng Điều** giữa `train_raft`, `val_raft` và toàn bộ 3 tập `test*`.
2. **Đào Hard-Negative Distractors bằng `HybridRetriever`:**
   * Với mỗi mẫu, gọi `retriever.search(question, top_k=25, candidate_k=25, mode="hybrid", query_embedding=q_vec)` (mất ~18 ms/mẫu trên CPU → 6.243 mẫu chạy xong trong ~110 giây).
   * **Nhóm A — Oracle + Hard Negatives ($P = 84\%$ mặc định, cấu hình qua `--oracle-ratio 0.84`):**
     * Giữ toàn bộ `evidence_chunk_ids` (1 chunk với `single_hop`, 2 chunks với `multi_hop`).
     * Chọn `5 - len(evidence_chunk_ids)` chunk có điểm RRF cao nhất mà **không thuộc `evidence_chunk_ids`** (ưu tiên ứng viên có `len(raw_text) <= 2.400` để hầu như không phải cắt chữ).
     * **Xáo trộn ngẫu nhiên thứ tự 5 tài liệu** (deterministic `seed = 42`) để chống thiên kiến vị trí (*Lost-in-the-Middle*).
   * **Nhóm B — Abstention / Distractors-Only ($1 - P = 16\%$, ~950 mẫu train + ~50 mẫu val; điểm cân bằng chống *Answer Bias* của Qwen2.5 mà không gây *Over-Refusal* theo *GRAB-RAG / PRISMRAG*; phân tầng đều 4 lĩnh vực và ưu tiên lấy trên các Điều có ≥ 2 câu hỏi để bảo vệ độ phủ kiến thức):**
     * **Cơ chế chống False Negative cấp Điều:** Loại khỏi danh sách ứng viên Top-25 **toàn bộ các chunk có cùng `(so_hieu, dieu_so)` với bất kỳ chunk nào trong `evidence_chunk_ids`** (tránh trường hợp nhét Khoản kế bên của cùng Điều luật có chứa câu trả lời rồi lại ép model từ chối!).
     * Chọn đúng 5 Hard Negatives khác Điều (rất giống ngữ nghĩa nhưng chắc chắn không phải căn cứ đúng).
     * Gán câu trả lời từ chối chuẩn 3 phần IRAC (xoay vòng ngẫu nhiên **5 biến thể** câu chữ tự nhiên nhưng thống nhất cấu trúc 3 phần để tránh học thuộc cứng 1 chuỗi ký tự):
       ```text
       **Kết luận:** Hiện tại cơ sở dữ liệu pháp luật được cung cấp chưa có đủ thông tin để kết luận chính xác câu hỏi này.
       **Căn cứ pháp lý:** Không tìm thấy điều khoản quy định trực tiếp trong các tài liệu pháp luật được cung cấp.
       **Giải thích:** Các đoạn văn bản đính kèm không đề cập trực tiếp đến tình huống hoặc chế tài bạn đang hỏi. Để tránh suy diễn sai lệch mức phạt hoặc trách nhiệm pháp lý, bạn vui lòng cung cấp thêm chi tiết tình huống hoặc tra cứu văn bản pháp luật chuyên ngành tương ứng.
       ```
3. **Cơ chế Format-Agnostic Context Budget (chống *Spurious Evidence-Rendering Gate*):**
   * **Không bao giờ cắt chunk Oracle.**
   * Nâng ngưỡng cắt distractor lên **`2.500` ký tự** (chỉ `21/5.501` chunks > 2.500 ký tự — `< 0,4%`) kết hợp ưu tiên chọn ứng viên Hard Negative $\le 2.400$ ký tự trong Top-25 → **gần như 0% distractor bị gắn dấu cắt**, triệt tiêu tín hiệu bề mặt phân biệt Oracle với Distractor.
   * Giữ cố định 5 tài liệu trên >99% mẫu; chỉ giảm bớt distractor xuống 4 hoặc 3 ở `< 0,3%` mẫu có Oracle siêu dài khiến tổng vượt **`8.800` ký tự** (~3.100 tokens, chừa thoải mái ~1.000 tokens cho System Prompt + Question + Answer trong cửa sổ `4.096`).
   * Ghi lại phân vị `p50 / p95 / p99 / max` độ dài ký tự, tỷ lệ `metadata_dropout` và số chunk bị cắt (mục tiêu $\approx 0\%$) vào `data/dataset/raft_stats.json`.
4. **Định dạng đầu ra JSONL (`train_raft.jsonl` & `val_raft.jsonl`):**
   ```json
   {
     "qa_id": "...",
     "raft_type": "oracle_single | oracle_multihop | abstention",
     "hop_type": "single_hop | multi_hop",
     "linh_vuc": "giao_thong",
     "oracle_positions": [3],
     "context_chunk_ids": ["...", "...", "...", "...", "..."],
     "context_chars": 4120,
     "messages": [
       {"role": "system", "content": "..."},
       {"role": "user", "content": "..."},
       {"role": "assistant", "content": "..."}
     ]
   }
   ```

### 4.4. Cấu hình Huấn luyện QLoRA trên Colab Pro (`notebooks/train_qwen_colab.ipynb`)

| Tham số | Giá trị thiết kế | Cơ sở học thuật / Phần cứng |
| :--- | :--- | :--- |
| **Backbone 4-bit** | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` | Mạnh nhất phân khúc 7B cho tiếng Việt & trích xuất cấu trúc; Unsloth giảm ~60% VRAM và tăng tốc ~2x. |
| **Độ dài ngữ cảnh** | `max_seq_length = 4096` | Chứa trọn 100% mẫu RAFT 5 chunks sau Oracle-Protected Context Budget. |
| **LoRA Config** | `r = 16`, `lora_alpha = 32` ($\alpha = 2r$), `lora_dropout = 0`, `bias = "none"`, `use_gradient_checkpointing = "unsloth"` | Theo khuyến nghị thực nghiệm **SaulLM-7B** (`arXiv:2403.03883`) & các giải ALQAC; áp dụng trên đủ **7 lớp linear**: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`. |
| **Loss Masking** | **`train_on_responses_only`** (`instruction_part="<|im_start|>user\n"`, `response_part="<|im_start|>assistant\n"`) | Chỉ tính loss trên phần trả lời IRAC của `assistant` (~12% chuỗi), không lãng phí 88% gradient học thuộc 5 đoạn luật input. |
| **Auto GPU Profile** | • **L4 (24GB — khuyến nghị):** `bs=2, accum=8, bf16=True` (~55–70 phút / 2 epochs)<br>• **A100 (40GB):** `bs=4, accum=4, bf16=True` (~25–35 phút)<br>• **T4 (16GB):** `bs=1, accum=16, fp16=True` (~2,5–3 giờ) | Tự nhận diện `vram_gb` & `is_bf16_supported()`, giữ **effective batch size = 16** ổn định trên mọi loại GPU (giảm phương sai gradient giữa mẫu Oracle và Abstention theo các thực nghiệm Legal RAFT 2024–2025). |
| **Optimizer & Schedule** | `optim = "adamw_8bit"`, **`learning_rate = 1e-4`**, `lr_scheduler_type = "cosine"`, `warmup_ratio = 0.05`, `weight_decay = 0.01`, `num_train_epochs = 2`, `max_grad_norm = 1.0`, `seed = 42` | `lr = 1e-4` + `eff_bs = 16` (~370 steps/epoch → ~740 steps tổng) là điểm cân bằng tối ưu cho `Qwen2.5-7B-Instruct` tránh *catastrophic forgetting* và overfit format so với `2e-4 / bs=8`. |
| **Checkpointing & Eval** | `eval_strategy = "steps"`, `eval_steps = 100`, `save_steps = 100`, `save_total_limit = 3`, `load_best_model_at_end = True`, `metric_for_best_model = "eval_loss"`, lưu trực tiếp vào Google Drive + cờ `RESUME_FROM_CHECKPOINT = True` | Đánh giá ~7 lần trong 2 epochs; chống mất công nếu Colab ngắt kết nối và tự giữ checkpoint có `eval_loss` tốt nhất. |

#### Cấu trúc 7 Cells gọn gàng của `notebooks/train_qwen_colab.ipynb`:
1. **Cell 1:** Kiểm tra GPU, chọn tự động profile (`L4 / A100 / T4`), cài `unsloth` & `trl` tương thích Colab.
2. **Cell 2:** Mount Google Drive (`/MyDrive/LAW_QA_AI_training/`), cấu hình đường dẫn `train_raft.jsonl`, `val_raft.jsonl`, thư mục `checkpoints/` và `final_adapter/`.
3. **Cell 3:** Nạp `Qwen2.5-7B-Instruct-bnb-4bit` + gắn LoRA 7 lớp; kiểm toán phân bố **độ dài token thực tế** bằng `tokenizer` của Qwen2.5 trên 100% mẫu `train_raft` + `val_raft` (xác nhận tỷ lệ vượt `4096` tokens $\approx 0\%$).
4. **Cell 4 (Kiểm định Masking & Smoke-Test bắt buộc — ~1 phút):** Áp dụng `train_on_responses_only`, in ra 1 mẫu đã giải mã phần `labels != -100` để **nhìn tận mắt 100% chỉ tính loss ở câu trả lời IRAC**, rồi chạy nhanh `15` steps trên `64` mẫu kiểm tra VRAM peak & đường loss giảm đều.
5. **Cell 5 (Full Training — 2 Epochs):** Chạy huấn luyện toàn tập với `eval_steps=100`, tự vẽ biểu đồ `train_loss` vs `eval_loss`, tự phục hồi nếu có checkpoint cũ trên Drive.
6. **Cell 6 (Đối chứng Base Qwen2.5 vs RAFT QLoRA & Sanity Check 4 ca):** Tận dụng `with model.disable_adapter():` (0 tốn thêm VRAM) để so sánh trực tiếp câu trả lời của **Base Qwen2.5-7B gốc** vs **RAFT QLoRA** trên 4 ca đại diện: (1) Single-Hop phạt giao thông (đúng số tiền), (2) Multi-Hop 2 Điều luật (trích đủ 2 Điều), (3) Abstention 5 tài liệu nhiễu (**True Abstention** — không bịa), (4) Câu đời thường có Oracle ở vị trí #4 (**Anti Over-Refusal** — phải trả lời đúng, không từ chối oan).
7. **Cell 7 (Lưu Adapter & Tùy chọn đẩy Hugging Face):** Lưu LoRA Adapter + tokenizer (~150 MB) vào Google Drive (`final_adapter/` + nén `.zip`) và (tùy chọn) đẩy lên Hugging Face Hub; nhắc ngắt runtime Colab ngay để tiết kiệm Compute Units.

---

## 5. Trường hợp Biên & Rủi ro cần Kiểm soát (Edge Cases)

| Rủi ro / Trường hợp biên | Cách phòng ngừa cụ thể trong thiết kế |
| :--- | :--- |
| **1. Rò rỉ tập `test*` vào lúc chọn checkpoint** | `val_raft.jsonl` được tách 5% bằng Group Split cấp Điều từ `train.jsonl` (0% trùng Điều với `train_raft` và 0% trùng Điều với `test*`). Cả 3 tập test giữ nguyên vẹn cho Stage 8. |
| **2. False Negative trên mẫu Abstention** | Khi tạo mẫu Abstention (16%), loại bỏ **toàn bộ chunks cùng `(so_hieu, dieu_so)`** của Oracle khỏi danh sách ứng viên Top-25 trước khi chọn 5 distractors. |
| **3. Mất độ phủ Điều khi chọn mẫu Abstention** | Chỉ ưu tiên chọn mẫu Abstention từ các Điều có $\ge 2$ câu hỏi trong `train_raft` (còn ít nhất 1 mẫu Oracle ở Điều đó), giữ gần như 100% các Điều train đều được học trả lời thật. |
| **4. Spurious Evidence-Rendering Gate & Cắt cụt đáp án** | Nâng ngưỡng cắt distractor lên `2.500` ký tự (`< 0,4%` chunks) và ưu tiên distractor $\le 2.400$ ký tự trong Top-25 để không tạo dấu cắt phân biệt Oracle/Distractor; giới hạn tổng ngữ cảnh `8.800` ký tự và kiểm đếm lại bằng tokenizer thật của Qwen2.5 ở Cell 3 Colab. |
| **5. Lệch cân bằng Answer Bias vs Over-Refusal** | Chọn điểm cân bằng `84% Oracle : 16% Abstention` (5 biến thể từ chối IRAC) + Metadata Dropout 25% + đối chứng trực tiếp `True Abstention` vs `False Refusal` trên `val_raft.jsonl` và với Base Qwen2.5 (`disable_adapter()`). |
| **6. Sai phiên bản Unsloth / TRL trên Colab** | Cố định lệnh cài chuẩn chính thức của Unsloth cho Colab và kiểm tra tường minh `train_on_responses_only` ở Cell 4 (smoke-test) trước khi tốn Compute Units chạy Full Training. |
| **7. Lệch Prompt giữa Train (Stage 7) và Eval/App (Stage 8)** | Tách riêng `src/training/prompt_templates.py` dùng chung duy nhất cho cả `pack_raft.py`, `train_qwen_colab.ipynb`, `src/eval/evaluate.py` và `app.py`. |

---

## 6. Phương án Kiểm thử & Cổng Nghiệm thu Stage 7

### 6.1. Kiểm thử cục bộ trên máy cá nhân (CPU) sau khi code
1. **Biên dịch & cú pháp:** `python -m py_compile src/training/prompt_templates.py src/training/pack_raft.py` + kiểm tra JSON & AST toàn bộ cells của `notebooks/train_qwen_colab.ipynb`.
2. **Smoke-test `pack_raft.py --limit 100 --dry-run`:** Chạy thử trên 100 mẫu đầu (vài giây) kiểm tra tỷ lệ `oracle_single / oracle_multihop / abstention`, phân bố vị trí `oracle_positions` (đều từ 1→5, không bị kẹt vị trí 1), và xác nhận `0` mẫu Abstention nào chứa chunk cùng Điều với Oracle.
3. **Chạy toàn tập `python src/training/pack_raft.py` (~2 phút CPU):**
   * Xác thực `train_raft.jsonl` + `val_raft.jsonl` cộng lại đủ `6.243` mẫu, `0` rò rỉ Điều giữa `train_raft` và `val_raft`, `0` mẫu vượt `max_context_chars = 8.800`, tỷ lệ chunk bị cắt $\approx 0\%$, tỷ lệ Metadata Dropout $\approx 25\%$, `100%` câu trả lời giữ nguyên 3 phần IRAC.
   * Xác thực phân bố `oracle_positions` phân bổ đồng đều ~20% cho mỗi vị trí 1..5.

### 6.2. Cổng Nghiệm thu trên Colab Pro trước khi sang Stage 8
* **Smoke-Test PASS:** Masking `train_on_responses_only` chỉ giữ đúng phần `assistant`, VRAM an toàn dưới giới hạn GPU, `train_loss` giảm rõ trong 15 steps đầu.
* **Full Training PASS:** `eval_loss` trên `val_raft.jsonl` giảm ổn định và không phân kỳ mạnh so với `train_loss`; 4 ca đối chứng **Base Qwen2.5 vs RAFT QLoRA** cho thấy RAFT QLoRA cải thiện rõ về bố cục 3 phần IRAC, trích đúng số tiền/Điều luật (cả Multi-Hop), đạt **True Abstention** trên ca nhiễu và **không bị Over-Refusal** khi Oracle ở vị trí #4.
* **Artifact đầu ra:** Thư mục LoRA Adapter (~150 MB) lưu an toàn trên Google Drive (và tùy chọn trên Hugging Face Hub), sẵn sàng nạp vào **Stage 8 (`src/eval/evaluate.py` & `app.py`)**.
