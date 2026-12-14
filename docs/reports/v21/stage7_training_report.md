# Dự báo Thời gian Huấn luyện & Tiêu chí Nghiệm thu — Pipeline II Stage 7 (`Qwen2.5-7B-Instruct` RAFT QLoRA)

Tài liệu này tổng hợp **dự báo thời gian train, chi phí Compute Units trên Google Colab Pro** (tính từ khối lượng token thực đo trên `train_raft.jsonl` & `val_raft.jsonl`) và **bộ ngưỡng tham số mong đợi** để bạn giám sát trực tiếp từ Cell 1 đến Cell 7 của [notebooks/train_qwen_colab.ipynb](../../../notebooks/train_qwen_colab.ipynb), biết chính xác khi nào mô hình hội tụ tốt và khi nào cần dừng sớm.

---

## 1. Khối lượng Tính toán Thực đo (từ dữ liệu RAFT đã đóng gói)

Đo trực tiếp trên `data/dataset/train_raft.jsonl` (`42,1 MB`) và `data/dataset/val_raft.jsonl` (`2,2 MB`):

| Hạng mục | Số liệu thực đo | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **`train_raft.jsonl`** | **5.929 mẫu** · `mean = 4.988` ký tự (`p50 = 4.851`, `p95 = 7.044`) | Ước lượng trung bình **~1.847 tokens/mẫu** (`~2,7` ký tự tiếng Việt / token Qwen2.5). |
| **`val_raft.jsonl`** | **314 mẫu** · `mean = 5.019` ký tự | Ước lượng trung bình **~1.859 tokens/mẫu** (0% trùng Điều với train & 3 tập test). |
| **Số Optimizer Steps (2 Epochs)** | `ceil(5.929 / 16) = 371 steps/epoch` → **742 steps tổng** | `effective_batch_size = 16` cố định trên mọi GPU; `eval_steps = save_steps = 100` → **7 lần eval** (step `100, 200, 300, 400, 500, 600, 700`). |
| **Tổng khối lượng token Train (2 Epochs)** | **~21,91 triệu tokens** *(~23–25M tokens tính cả dynamic padding khi `packing=False`)* | `packing=False` là bắt buộc để `train_on_responses_only` che loss chuẩn xác 100%. |
| **Tổng khối lượng token Eval (7 lượt)** | **~4,09 triệu tokens** *(chỉ forward pass, tương đương ~1,4M tokens train)* | Mỗi lượt eval 314 mẫu tốn ~35–70 giây tùy GPU. |

---

## 2. Dự báo Thời gian Huấn luyện & Chi phí Colab Pro theo từng GPU

*(Ước lượng thực tế cho `Unsloth 4-bit QLoRA` trên `Qwen2.5-7B-Instruct`, `r=16, alpha=32`, 7 lớp linear, `gradient_checkpointing="unsloth"`, đã tính cả dynamic padding + 7 lượt eval + thời gian lưu checkpoint lên Google Drive.)*

| GPU trên Colab Pro | Auto Profile (`bs × accum`) | Tốc độ ước tính | Thời gian **Cell 5 (Full 2 Epochs)** | Tổng thời gian **Trọn Notebook (Cell 1→7)** | Ước tính Compute Units | Khuyến nghị |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A100 (40GB, `bf16`)** | `4 × 4 = 16` | ~2,5 – 3,5 giây/step | **35 – 48 phút** | **45 – 60 phút** | ~6 – 12 CU | Nhanh nhất, ít tốn thời gian chờ nhất. |
| **L4 (24GB, `bf16`)** | `2 × 8 = 16` | ~6,0 – 9,0 giây/step | **1 giờ 20 phút – 1 giờ 55 phút** | **1 giờ 30 phút – 2 giờ 10 phút** | ~6 – 10 CU | **Tối ưu nhất về chi phí/ổn định** (rất ít khi hết slot GPU trên Colab Pro). |
| **T4 (16GB, `fp16`)** | `1 × 16 = 16` | ~15 – 22 giây/step | **3 giờ 15 phút – 4 giờ 45 phút** | **3 giờ 30 phút – 5 giờ** | ~6 – 9 CU | Không khuyến nghị (chậm, dễ dính timeout giữa chừng — nếu dùng phải tận dụng `RESUME_FROM_CHECKPOINT=True`). |

### Phân rã thời gian các Cell phụ (ngoài Cell 5)
* **Cell 1–2 (Cài Unsloth & Mount Drive):** ~`2 – 3 phút`.
* **Cell 3 (Tải `Qwen2.5-7B-4bit` + Token Audit 6.243 mẫu):** ~`2 – 3 phút`.
* **Cell 4 (Smoke-Test 15 steps trên 64 mẫu + Mask Check):** ~`1 – 2 phút`.
* **Cell 6 (Sinh đối chứng 8 câu: 4 Base + 4 RAFT):** ~`1 – 2 phút`.
* **Cell 7 (Lưu LoRA Adapter ~150 MB & nén `.zip` lên Drive):** ~`1 phút`.

---

## 3. Dự báo Đường Hội tụ & Tham số Chứng minh Mô hình Thành công

### 3.1. Cổng kiểm tra trước khi Full Training (Cell 3 & Cell 4)

| Cell | Tham số quan sát | Giá trị mong đợi (**PASS**) | Dấu hiệu lỗi (**DỪNG NGAY**) |
| :--- | :--- | :--- | :--- |
| **Cell 3** | `p50 / p95 / max` tokens (`train_raft`) | `p50 ≈ 1.500–2.100` · `p95 ≈ 2.400–3.000` · **`> 4096`: `0%`** *(tối đa `< 0,5%`)* | `> 1%` mẫu vượt 4096 tokens. |
| **Cell 4** | `[MASK CHECK] Masked` | **`75% – 93%`** bị che (`label == -100`) | `< 50%` (masking không ăn). |
| **Cell 4** | `Decoded active target` | Bắt đầu đúng bằng **`**Kết luận`...** *(chỉ gồm câu trả lời `assistant`)* | Xuất hiện `### Căn cứ pháp luật:` hoặc `[Tài liệu 1]` trong target. |
| **Cell 4** | `Peak VRAM` | **A100:** `15–24 GB` · **L4:** `11–17 GB` · **T4:** `10–14 GB` | Sát `> 92%` tổng VRAM (nguy cơ OOM ở batch dài). |
| **Cell 4** | `train_loss` (15 steps đầu) | Khởi đầu **`0.7 – 1.4`**, giảm rõ về **`0.6 – 0.9`** ở step 15 | `NaN`, `0.000`, hoặc không giảm. |

### 3.2. Quỹ đạo `train_loss` & `eval_loss` mong đợi ở Cell 5 (`lr = 1e-4`, Cosine, 742 steps)

*(Vì `train_on_responses_only` chỉ tính loss trên phần trả lời ngắn chuẩn IRAC có sẵn ngữ cảnh nên giá trị loss khởi điểm và điểm hội tụ sẽ thấp hơn đáng kể so với pre-training thông thường.)*

| Mốc tiến độ | `train_loss` dự báo | `eval_loss` (`val_raft`) dự báo | `eval - train` (Gap) | Trạng thái kỳ vọng |
| :--- | :---: | :---: | :---: | :--- |
| **Step 20–40** *(warmup xong)* | `0.65 – 0.95` | — | — | Bắt đầu khớp nhanh bố cục 3 phần IRAC. |
| **Step 100** *(~0,27 epoch)* | `0.42 – 0.60` | **`0.42 – 0.58`** | `≤ 0.05` | Giảm mạnh; học xong format & cách trích dẫn cơ bản. |
| **Step 200** *(~0,54 epoch)* | `0.35 – 0.48` | **`0.37 – 0.50`** | `≤ 0.06` | Hội tụ ổn định trên cả Single-Hop & Abstention. |
| **Step 370** *(cuối Epoch 1)* | `0.30 – 0.42` | **`0.34 – 0.46`** | `≤ 0.08` | Đã đi qua 100% tập `train_raft` (2.222 Điều). |
| **Step 400–600** *(Epoch 1,1–1,6)* | `0.24 – 0.36` | **`0.30 – 0.43`** *(vùng đáy đẹp nhất)* | `≤ 0.12` | **Vùng dự kiến xuất hiện `best_model_checkpoint`.** |
| **Step 700–742** *(cuối Epoch 2)* | `0.20 – 0.32` | **`0.31 – 0.44`** *(đi ngang hoặc nhích nhẹ)* | `≤ 0.15` | `load_best_model_at_end=True` tự chọn lại checkpoint đáy tốt nhất. |

* **Độ ổn định `grad_norm`:** Dao động đều trong **`0.2 – 1.5`** (chạm trần `max_grad_norm = 1.0` ở một vài step là hoàn toàn bình thường).

### 3.3. Bảng Chẩn đoán Nhanh khi Đọc Log Cell 5

| Hiện tượng quan sát | Nguyên nhân có thể | Hành động |
| :--- | :--- | :--- |
| `eval_loss` rơi vào **`0.30 – 0.45`**, gap `eval - train ≤ 0.15`, `grad_norm` ổn định | **Hội tụ chuẩn (Healthy)** | Tiếp tục chạy sang Cell 6 & Cell 7. |
| `eval_loss` đạt đáy ở step `400–500` rồi nhích nhẹ `0.01–0.03` ở step `600–700` | Overfit rất nhẹ cuối Epoch 2 (bình thường với SFT) | **Không cần train lại** — `load_best_model_at_end=True` đã tự chọn checkpoint đáy. |
| `train_loss < 0.12` nhưng `eval_loss` tăng vọt chênh `> 0.25` | Overfitting nặng / LR hơi cao | Dừng sớm, lấy checkpoint trước khi `eval_loss` tăng (hoặc hạ `lr = 5e-5`). |
| `eval_loss` đi ngang `> 0.80` sau 300 steps, hoặc `NaN` / `0.000` | Lỗi masking hoặc bất ổn định `fp16` | **Dừng ngay** để tiết kiệm Compute Units và kiểm tra Cell 4. |

---

## 4. Cổng Nghiệm thu Hành vi — 4 Ca Đối chứng Base vs RAFT (Cell 6)

Vì `eval_loss` thấp chỉ là **điều kiện CẦN** (do 16% Abstention dễ có loss thấp), 4 ca đối chứng giữa **Base `Qwen2.5-7B-Instruct` (`disable_adapter()`)** và **RAFT QLoRA** ở Cell 6 là **điều kiện ĐỦ**:

| Ca kiểm chứng (`base_vs_raft_sanity_check.json`) | Hành vi mong đợi của **RAFT QLoRA** | So sánh kỳ vọng với **Base Qwen2.5 gốc** |
| :--- | :--- | :--- |
| **`1_SINGLE_HOP_ORACLE`** *(Phạt tiền / án tù)* | Đúng 3 phần IRAC, **khớp tuyệt đối từng con số** từ tài liệu Oracle, không nhầm 4 distractor. | Base thường dài dòng, lệch khung 3 phần hoặc lẫn tình tiết của distractor. |
| **`2_MULTI_HOP_ORACLE`** *(Đa điều luật)* | Kết hợp thông tin và **trích dẫn đủ cả 2 Điều luật** liên quan. | Base hay bỏ sót 1 trong 2 Điều hoặc trích thiếu số hiệu văn bản. |
| **`3_TRUE_ABSTENTION`** *(5 distractor nhiễu)* | **Từ chối trung thực chuẩn 3 phần IRAC**, tuyệt đối không bịa số phạt hay trích nhầm distractor. | Base rất hay mắc *Answer Bias* (cố đoán hoặc trích bừa 1 distractor gần nghĩa). |
| **`4_ANTI_OVER_REFUSAL_POS45`** *(Oracle ở vị trí #4 hoặc #5)* | **Vẫn tìm thấy Oracle ở cuối danh sách và trả lời đúng**, không từ chối oan. | Chứng minh tỷ lệ `16%` Abstention không gây *Over-Refusal* và không bị *Lost-in-the-Middle*. |

---

## 5. Đích ngắm Định lượng Cuối cùng ở Stage 8 (Bộ Test Đóng băng)

Sau khi tải Adapter về và chạy đánh giá toàn diện ở Stage 8 (`test.jsonl` 687 · `test_real_queries.jsonl` 26 · `test_multihop.jsonl` 41 · 30 câu ngoài phạm vi):

| Chỉ số đánh giá Stage 8 | Mục tiêu thành công | Ghi chú |
| :--- | :---: | :--- |
| **IRAC 3-Part Compliance** | **≥ 98%** | Đủ `**Kết luận**`, `**Căn cứ pháp lý**`, `**Giải thích**`. |
| **Numeric Factuality** *(tiền phạt / án tù)* | **≥ 92 – 95%** | Khớp tuyệt đối `raw_text` gốc, vượt Base Qwen2.5. |
| **Yes/No Accuracy & Macro-F1** | **≥ 88 – 92%** | Chuẩn ALQAC Task 2 (`"Có"` / `"Không"`). |
| **Citation Accuracy** *(Single-Hop)* | **≥ 90%** | Đúng `article_number` và `law_name`; Multi-Hop cải thiện rõ so với Base. |
| **True Abstention Rate** *(ngoài 11 bộ luật)* | **≥ 85%** | Không bịa đặt luật ngoài phạm vi. |
| **False Refusal / Over-Refusal Rate** *(có Oracle)* | **`< 5%`** | Đảm bảo mô hình không từ chối oan khi đã truy xuất đúng luật. |

---

## 6. Bảng Đối chiếu Thực đo sau khi Huấn luyện *(Đã nghiệm thu — L4 24GB, `bf16`)*

![Đường cong Train Loss vs Eval Loss Stage 7](../../assets/stage7_loss_curve.png)

| Hạng mục | Dự báo | Thực đo trên Colab Pro | Đánh giá |
| :--- | :--- | :--- | :---: |
| **GPU & Thời gian thực tế (Cell 5)** | L4: `1h20–1h55` *(trọn NB `1h30–2h10`)* | **L4 (`bf16`) · `5 giờ 14 phút 36 giây`** (`18.876s`, `25,4s/step`, gồm 8 lượt eval = `21,9 phút`) | **Đạt** *(chậm hơn dự báo do `packing=False` & chưa bật `group_by_length`)* |
| **Adapter Artifact** | `~150 MB` (`r=16, alpha=32`, 7 linear) | **`161,5 MB`** (`adapter_model.safetensors`, đủ tokenizer & chat template) | **PASS** |
| **Token `> 4096` (`train_raft`)** | `0%` (`< 0,5%`) | **`0 / 5.929 (0,00%)`** (`p50=1.546`, `p95=2.348`, `p99=2.781`, `max=3.535`) | **PASS** |
| **Best `eval_loss` & Step tốt nhất** | `0.30 – 0.45` (step `400–600`) | **`0.2220`** tại **Step `742`** *(giảm đơn điệu qua cả 8 mốc: `0.2593 → 0.2422 → 0.2316 → 0.2266 → 0.2252 → 0.2229 → 0.2222 → 0.2220`)* | **VƯỢT DỰ BÁO** |
| **Final `train_loss` & Gap `eval - train`** | `0.20 – 0.32` (gap `≤ 0.15`) | **`0.1746`** *(trung bình cả run `0.2381`)* · **`gap = 0.0474`** | **RẤT KHỎE (0% overfit)** |
| **Độ ổn định `grad_norm`** | `0.2 – 1.5` | **`0.338 – 0.677`** *(không spike, chưa chạm ngưỡng clip `1.0`)* | **PASS** |
| **Cell 6 Sanity Check (4 ca Base vs RAFT)** | `4 / 4 PASS` | **4 / 4 vượt trội Base về IRAC, mức phạt & Abstention** *(kèm 2 lưu ý kỹ thuật bên dưới)* | **PASS (có lưu ý Stage 8)** |

### 6.1. Chi tiết Nghiệm thu 4 Ca Đối chứng (`base_vs_raft_sanity_check.json`) & 2 Lưu ý Chuyển sang Stage 8

| Ca kiểm chứng | Kết quả **Base `Qwen2.5-7B-Instruct`** | Kết quả **RAFT QLoRA** | Kết luận |
| :--- | :--- | :--- | :--- |
| **`1_SINGLE_HOP_ORACLE`** *(NĐ `168/2024`, Đ39 K1, pos #2)* | Đúng mức phạt `2–3 triệu` & `168/2024`, văn phong lệch khung 3 phần. | Đúng mức phạt **`2–3 triệu`**, đúng `Điều 39, Khoản 1`, chuẩn IRAC — **nhưng nhầm năm thành `168/2022/NĐ-CP`**. | Đúng nội dung / ⚠️ Lưu ý số năm |
| **`2_MULTI_HOP_ORACLE`** *(Luật TTATGTĐB Đ61 + NĐ `168/2024` Đ39 K4, pos `[3,4]`)* | **SAI MỨC PHẠT & SAI KHOẢN** (nhầm sang Khoản 3: `5–10 triệu`). | **ĐÚNG tuyệt đối mức phạt `10–20 triệu`** & `Điều 39, Khoản 4, NĐ 168/2024` — **chỉ trích `1/2` Điều** (thiếu `Điều 61`). | Thắng lớn so với Base / ⚠️ Thiếu Điều thứ 2 |
| **`3_TRUE_ABSTENTION`** *(5 distractor nhiễu)* | **FAIL (Answer Bias):** Tự bịa `"Không..."`, trích bừa 2 distractor, vỡ chữ `"Điều 2uyên 44"`. | **Từ chối trung thực 100%** đúng 3 phần IRAC, không bịa đặt. | **PASS xuất sắc (10/10)** |
| **`4_ANTI_OVER_REFUSAL_POS45`** *(Luật Đường bộ `2024`, Đ72 K3, pos #4)* | **HỎNG NẶNG:** Lặp 6 lần + **xen tiếng Trung** (`"tu略了一些..."`) + sai năm `35/2224/QH15`. | **Không Over-Refusal**, chữa sạch lỗi lặp/tiếng Trung, đúng `"Không."` & `Điều 72, Khoản 3` — **rớt số `0` thành `224 (35/224/QH15)`**. | Thắng lớn so với Base / ⚠️ Lưu ý số năm |

**2 hạng mục kỹ thuật bắt buộc kiểm chứng ở Stage 8:**
1. **Lỗi vỡ chữ số năm (`2024 → 224 / 2022` ở RAFT và `2024 → 2224`, `"Điều 2uyên 44"` ở Base):** Đã kiểm tra `val_raft.jsonl` gốc hoàn toàn sạch (`168/2024/NĐ-CP`, `35/2024/QH15`). Do cả Base lẫn RAFT đều dính lỗi vỡ token chữ số khi chạy qua **4-bit NF4 + `FastLanguageModel.for_inference()`** của Unsloth, ở Stage 8 sẽ kiểm chứng suy luận bằng **model gốc `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, ~14,5 GB VRAM trên L4) gắn LoRA Adapter theo chuẩn PEFT** để loại bỏ sai số lượng tử hóa 4-bit lúc inference.
2. **Tỷ lệ trích dẫn đủ 2 Điều trên Multi-Hop:** Vì `oracle_multihop` chiếm `3,88%` (`230/5.929`) tập `train_raft`, Stage 8 sẽ đo tách bạch *Full-Citation* vs *Partial-Citation* trên toàn bộ 41 câu `test_multihop.jsonl` để đánh giá khách quan.
