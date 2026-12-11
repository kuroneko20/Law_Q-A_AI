# Báo cáo Đánh giá Đa tầng Stage 8 — `Base Qwen2.5-7B-Instruct` vs `RAFT QLoRA`

Đánh giá tự động bằng `src/eval/evaluate.py` trên trọn bộ **5 lát cắt đóng băng** của Dataset v2.1 (`test`, `test_real_clean`, `test_real_raw`, `test_multihop`, `test_abstention`).

## 1. Bảng Tổng hợp End-to-End theo từng Lát cắt

| Lát cắt | Mô hình | n | IRAC 3-Part | Clean (0 CJK/Loop) | Yes/No Acc (F1) | Art Full Cit | Exact Statute+Yr | Year Glitch | Numeric Fact | False Refusal (Hit) | True Abstention |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `test` | Base Qwen2.5-7B | 687 | 99.42% | 99.85% | 75.43% (79.70%) | 88.21% | 88.06% | 0.00% | 68.89% | 0.61% | 0.00% |
| `test` | **RAFT QLoRA** | 687 | 100.00% | 100.00% | 85.12% (89.04%) | 86.03% | 86.03% | 0.00% | 83.70% | 5.31% | 25.00% |
| `test_real_clean` | Base Qwen2.5-7B | 26 | 100.00% | 100.00% | 75.00% (80.00%) | 76.92% | 76.92% | 0.00% | 66.67% | 0.00% | 0.00% |
| `test_real_clean` | **RAFT QLoRA** | 26 | 100.00% | 100.00% | 75.00% (84.44%) | 50.00% | 50.00% | 0.00% | 50.00% | 40.00% | 50.00% |
| `test_real_raw` | Base Qwen2.5-7B | 26 | 100.00% | 100.00% | 75.00% (80.00%) | 76.92% | 76.92% | 0.00% | 66.67% | 0.00% | 0.00% |
| `test_real_raw` | **RAFT QLoRA** | 26 | 100.00% | 100.00% | 75.00% (84.44%) | 50.00% | 50.00% | 0.00% | 50.00% | 40.00% | 50.00% |
| `test_multihop` | Base Qwen2.5-7B | 41 | 95.12% | 100.00% | 44.44% (52.49%) | 29.27% | 29.27% | 0.00% | 28.57% | 0.00% | 0.00% |
| `test_multihop` | **RAFT QLoRA** | 41 | 100.00% | 100.00% | 61.11% (71.95%) | 24.39% | 24.39% | 0.00% | 14.29% | 13.33% | 28.57% |
| `test_abstention` | Base Qwen2.5-7B | 30 | 70.00% | 100.00% | — | — | — | 0.00% | — | — | **50.00%** |
| `test_abstention` | **RAFT QLoRA** | 30 | 100.00% | 100.00% | — | — | — | 0.00% | — | — | **100.00%** |

## 2. Đánh giá Pure Generation (Chỉ tính trên các ca `retrieval_status == full_hit`)

| Lát cắt | Mô hình | Full-Hit n | Yes/No Acc (F1) | Art Full Cit | Art Partial Cit | Exact Statute+Yr | Numeric Fact | False Refusal |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `test` | Base Qwen2.5-7B | 659 | 75.18% (79.46%) | 91.50% | 91.50% | 91.35% | 70.45% | 0.61% |
| `test` | **RAFT QLoRA** | 659 | 86.13% (89.47%) | 89.38% | 89.38% | 89.38% | 85.61% | 5.31% |
| `test_real_clean` | Base Qwen2.5-7B | 20 | 80.00% (92.86%) | 90.00% | 90.00% | 90.00% | 60.00% | 0.00% |
| `test_real_clean` | **RAFT QLoRA** | 20 | 80.00% (92.86%) | 60.00% | 60.00% | 60.00% | 60.00% | 40.00% |
| `test_real_raw` | Base Qwen2.5-7B | 20 | 80.00% (92.86%) | 90.00% | 90.00% | 90.00% | 60.00% | 0.00% |
| `test_real_raw` | **RAFT QLoRA** | 20 | 80.00% (92.86%) | 60.00% | 60.00% | 60.00% | 60.00% | 40.00% |
| `test_multihop` | Base Qwen2.5-7B | 15 | 62.50% (76.19%) | 73.33% | 100.00% | 73.33% | 100.00% | 0.00% |
| `test_multihop` | **RAFT QLoRA** | 15 | 62.50% (70.83%) | 60.00% | 86.67% | 60.00% | 0.00% | 13.33% |

## 3. Tóm tắt Chênh lệch chính (`RAFT QLoRA − Base Qwen2.5-7B`)

| Chỉ số trọng tâm | Base Qwen2.5-7B | RAFT QLoRA | Delta (`RAFT − Base`) |
| :--- | :-: | :-: | :-: |
| **IRAC 3-Part (`test`, n=687)** | 99.42% | 100.00% | +0.58% |
| **Clean Output 0 CJK/Loop (`test`)** | 99.85% | 100.00% | +0.15% |
| **Yes/No Accuracy (`test` full-hit)** | 75.18% | 86.13% | +10.95% |
| **Exact Statute+Year (`test` full-hit)** | 91.35% | 89.38% | -1.97% |
| **Numeric Factuality (`test` full-hit)** | 70.45% | 85.61% | +15.16% |
| **True Abstention (`test_abstention`, n=30)** | 50.00% | 100.00% | +50.00% |
| **False Refusal (`test` full-hit, thấp hơn = tốt hơn)** | 0.61% | 5.31% | +4.70% |

---

## 4. Xác minh Giả thuyết Kỹ thuật (`bfloat16` gốc + PEFT LoRA vs 4-bit Unsloth)

Ở bước kiểm chứng cuối Stage 7 (chạy suy luận trên 4-bit NF4 + `FastLanguageModel.for_inference()` của Unsloth), cả Base lẫn RAFT từng xuất hiện lỗi vỡ chữ số năm (`168/2024 → 168/2022`, `2024 → 224/2224`) và lặp tiếng Trung. Ở Stage 8, khi chuyển sang nạp **`Qwen/Qwen2.5-7B-Instruct` bản `bfloat16` gốc (~14,5 GB VRAM trên L4) + gắn LoRA Adapter bằng `peft.PeftModel` chuẩn**:
- **4/4 ca đối chứng (`stage8_bf16_sanity_check.json`):** Lỗi vỡ năm biến mất hoàn toàn (`Nghị định 168/2024/NĐ-CP`, `Luật Đường bộ 2024 (35/2024/QH15)`).
- **Toàn bộ `810 / 810` mẫu của RAFT QLoRA:** **`0 / 810` (`0,00%`) Year Glitch**, **`0 / 810` (`0,00%`) ký tự CJK**, **`0 / 810` (`0,00%`) lỗi lặp vô hạn**, và **`810 / 810` (`100,00%`) tuân thủ bố cục 3 phần IRAC**.

---

## 5. Phân tích Lỗi Trung thực & Hướng Cải tiến (Error Analysis & Future Work)

Soi trực tiếp `116` ca lỗi trong `data/eval/stage8_error_analysis.jsonl` cho thấy 3 phát hiện cốt lõi:

1. **Trade-off giữa True Abstention (`100%`) và Over-Refusal trên câu hỏi đời thường (`test_real` `40%`):**
   - Trên 30 câu hỏi ngoài phạm vi 11 bộ luật (`test_abstention`), RAFT đạt **`100,00%` (`30/30`)** từ chối trung thực so với Base chỉ **`50,00%` (`15/30`)** (`+50%`), đồng thời từ chối được **`30,23%`** các ca Retrieval Miss (Base `0,00%`, bịa 43/43).
   - Tuy nhiên, trên `test_real` (`20` câu `full_hit` viết bằng khẩu ngữ đời thường có *lexical overlap* thấp ~`49%`), RAFT bị từ chối oan **`8/20` (`40,00%`)** (so với `5,31%` trên `test` chuẩn). Nguyên nhân: tỷ lệ `16%` Abstention trong `train_raft.jsonl` kết hợp với việc các mẫu Abstention có độ trùng từ vựng thấp khiến model học một *shortcut* thận trọng quá mức khi gặp câu khẩu ngữ ngắn.
   - **Hướng cải tiến v2.2:** Hạ tỷ lệ Abstention xuống `8–10%` kết hợp *Difficulty-Aware Calibration* (tăng trọng số các mẫu Oracle khẩu ngữ/low-overlap trong tập train). Trong Demo Web `app.py`, cột phải luôn hiển thị **Top-5 điều luật + bảng Metadata chế tài trích trực tiếp từ `docstore.jsonl`** để người dùng luôn tra cứu được căn cứ gốc kể cả khi mô hình thận trọng từ chối.

2. **Giải mã `Numeric Factuality = 85,61%` trên `test` (`+15,16%` so với Base `70,45%`):**
   - Soi các ca `numeric_mismatch` cho thấy nhiều trường hợp mô hình **không bịa số**, mà trả lời theo **Khoản cao hơn hoặc tổng hợp nhiều Khoản của cùng một Điều luật** cùng xuất hiện trong Top-5 retrieval khi câu hỏi không chỉ định rõ Khoản (ví dụ hỏi *"mức phạt tù cao nhất tội giả mạo trong công tác"*, RAFT trả lời `20 năm` theo Khoản 4 Điều 359 trong khi Gold chỉ sinh từ chunk Khoản 3 `7–15 năm`).

3. **Nút thắt Multi-Hop (`test_multihop`, `n = 41`):**
   - Nút thắt chính nằm ở tầng truy xuất 1 lượt (`Full-Ev@5 = 15/41 = 36,59%` với Hybrid RRF 1:1). Trên 15 ca tìm đủ 2 chứng cứ, RAFT đạt `Art Partial = 86,67%` và `Art Full = 60,00%`, đồng thời vượt Base rõ rệt ở Yes/No E2E (`+16,67%` Acc / `+19,46%` Macro-F1). Hướng cải tiến: áp dụng **Weighted RRF / Cross-Encoder Reranker / Query Decomposition** cho truy vấn đa điều luật.
