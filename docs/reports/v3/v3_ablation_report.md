# Báo cáo Ablation Study 3 chiều (`v3 Stage 4`) — `Base` vs `RAFT v2.1` vs `RAFT v3.0`

Đánh giá tự động trên toàn bộ các lát cắt `eval_inputs_v3.jsonl` bằng `src/eval/evaluate.py`.

## 1. Bảng So sánh Toàn diện theo Lát cắt (End-to-End)

| Lát cắt | Mô hình | n | IRAC | Clean | Yes/No Acc (F1) | Exact Statute+Yr | Numeric Fact | Broad Comp | False Refusal (Hit) | True Abstention |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `test` | Base Qwen2.5-7B | 687 | 99.42% | 99.85% | 80.62% (81.64%) | 88.06% | 68.89% | — | 0.61% | 0.00% |
| `test` | RAFT v2.1 | 687 | 100.00% | 100.00% | 85.12% (89.04%) | 86.03% | 83.70% | — | 5.31% | 25.00% |
| `test` | **RAFT v3.0** | 687 | 100.00% | 100.00% | 89.97% (91.90%) | 88.94% | 82.96% | — | 1.37% | 21.43% |
| `test_real_clean` | Base Qwen2.5-7B | 26 | 100.00% | 100.00% | 75.00% (80.00%) | 76.92% | 66.67% | — | 0.00% | 0.00% |
| `test_real_clean` | RAFT v2.1 | 26 | 100.00% | 100.00% | 75.00% (84.44%) | 50.00% | 50.00% | — | 40.00% | 50.00% |
| `test_real_clean` | **RAFT v3.0** | 26 | 100.00% | 100.00% | 75.00% (84.44%) | 61.54% | 83.33% | — | 25.00% | 25.00% |
| `test_real_raw` | Base Qwen2.5-7B | 26 | 100.00% | 100.00% | 75.00% (80.00%) | 76.92% | 66.67% | — | 0.00% | 0.00% |
| `test_real_raw` | RAFT v2.1 | 26 | 100.00% | 100.00% | 75.00% (84.44%) | 50.00% | 50.00% | — | 40.00% | 50.00% |
| `test_real_raw` | **RAFT v3.0** | 26 | 100.00% | 100.00% | 75.00% (84.44%) | 61.54% | 83.33% | — | 25.00% | 25.00% |
| `test_real_public_v3` | Base Qwen2.5-7B | 41 | 100.00% | 100.00% | 61.90% (57.41%) | 70.73% | 66.67% | — | 0.00% | 0.00% |
| `test_real_public_v3` | RAFT v2.1 | 41 | 100.00% | 100.00% | 52.38% (65.77%) | 39.02% | 33.33% | — | 48.65% | 100.00% |
| `test_real_public_v3` | **RAFT v3.0** | 41 | 100.00% | 100.00% | 71.43% (75.00%) | 51.22% | 33.33% | — | 16.22% | 100.00% |
| `test_real_v3_combined` | Base Qwen2.5-7B | 67 | 100.00% | 100.00% | 65.52% (64.07%) | 73.13% | 66.67% | — | 0.00% | 0.00% |
| `test_real_v3_combined` | RAFT v2.1 | 67 | 100.00% | 100.00% | 58.62% (71.26%) | 43.28% | 44.44% | — | 45.61% | 60.00% |
| `test_real_v3_combined` | **RAFT v3.0** | 67 | 100.00% | 100.00% | 72.41% (77.42%) | 55.22% | 66.67% | — | 19.30% | 40.00% |
| `test_persona_scenario` | Base Qwen2.5-7B | 49 | 100.00% | 100.00% | 73.68% (75.64%) | 79.59% | 93.33% | 87.34% | 0.00% | 0.00% |
| `test_persona_scenario` | RAFT v2.1 | 49 | 100.00% | 100.00% | 78.95% (79.49%) | 75.51% | 86.67% | 67.34% | 10.00% | 33.33% |
| `test_persona_scenario` | **RAFT v3.0** | 49 | 100.00% | 100.00% | 89.47% (88.15%) | 81.63% | 80.00% | 91.27% | 0.00% | 0.00% |
| `test_multihop` | Base Qwen2.5-7B | 41 | 95.12% | 100.00% | 61.11% (65.41%) | 29.27% | 28.57% | — | 0.00% | 0.00% |
| `test_multihop` | RAFT v2.1 | 41 | 100.00% | 100.00% | 72.22% (80.70%) | 24.39% | 14.29% | — | 13.33% | 28.57% |
| `test_multihop` | **RAFT v3.0** | 41 | 100.00% | 100.00% | 72.22% (75.77%) | 26.83% | 57.14% | — | 6.67% | 14.29% |
| `test_broad_sanction` | Base Qwen2.5-7B | 46 | 91.30% | 100.00% | — | 97.83% | 87.80% | 59.80% | 0.00% | — |
| `test_broad_sanction` | RAFT v2.1 | 46 | 100.00% | 100.00% | — | 84.78% | 85.37% | 53.37% | 9.52% | — |
| `test_broad_sanction` | **RAFT v3.0** | 46 | 100.00% | 100.00% | — | 95.65% | 82.93% | 83.67% | 0.00% | — |
| `test_ood_external` | Base Qwen2.5-7B | 92 | 100.00% | 98.91% | 92.31% (90.23%) | 88.04% | 77.78% | 100.00% | 0.00% | 0.00% |
| `test_ood_external` | RAFT v2.1 | 92 | 100.00% | 100.00% | 69.23% (87.50%) | 81.52% | 83.33% | 100.00% | 12.22% | 100.00% |
| `test_ood_external` | **RAFT v3.0** | 92 | 100.00% | 100.00% | 76.92% (84.03%) | 86.96% | 88.89% | 100.00% | 5.56% | 100.00% |
| `test_ood_unseen_article` | Base Qwen2.5-7B | 9 | 100.00% | 88.89% | 100.00% (50.00%) | 88.89% | 100.00% | — | 0.00% | — |
| `test_ood_unseen_article` | RAFT v2.1 | 9 | 100.00% | 100.00% | 0.00% (0.00%) | 44.44% | 100.00% | — | 55.56% | — |
| `test_ood_unseen_article` | **RAFT v3.0** | 9 | 100.00% | 100.00% | 50.00% (33.33%) | 77.78% | 100.00% | — | 22.22% | — |
| `test_abstention_v3` | Base Qwen2.5-7B | 100 | 83.00% | 100.00% | — | — | — | — | — | **36.00%** |
| `test_abstention_v3` | RAFT v2.1 | 100 | 100.00% | 100.00% | — | — | — | — | — | **98.00%** |
| `test_abstention_v3` | **RAFT v3.0** | 100 | 100.00% | 100.00% | — | — | — | — | — | **94.00%** |

## 2. Tóm tắt Chênh lệch Cải thiện chính (`RAFT v3.0` vs `RAFT v2.1` & `Base`)

| Chỉ số trọng tâm | Base | RAFT v2.1 | RAFT v3.0 | Delta (`v3 − v2.1`) | Delta (`v3 − Base`) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **Yes/No Macro-F1 (`test` full-hit)** | 81.60% | 89.47% | **92.47%** | +3.00% | +10.87% |
| **Numeric Factuality (`test` full-hit)** | 70.45% | 85.61% | **84.85%** | -0.76% | +14.40% |
| **Exact Statute+Year (`test` full-hit)** | 91.35% | 89.38% | **92.26%** | +2.88% | +0.91% |
| **Broad Sanction Completeness (full-hit)** | 60.20% | 57.83% | **86.26%** | +28.43% | +26.06% |
| **False Refusal (`test_real_v3_combined` full-hit, thấp hơn tốt hơn)** | 0.00% | 45.61% | **19.30%** | -26.31% | +19.30% |
| **True Abstention (`test_abstention_v3`)** | 36.00% | 98.00% | **94.00%** | -4.00% | +58.00% |
| **External OOD Exact Statute+Yr (`test_ood_external`)** | 90.00% | 83.33% | **88.89%** | +5.56% | -1.11% |

---

## 3. Tóm tắt Huấn luyện `RAFT v3.0` & Biểu đồ Ablation Study

* **Đóng gói RAFT Calibrated (`src/training/pack_raft.py --preset v3`):**
  * `train_raft_v3.jsonl`: **`6.600` mẫu** (`5.195` `oracle_single`, `422` `oracle_broad_sanction`, `323` `oracle_multihop`, `660` `abstention` = **`10,0%`**, `24,58%` metadata dropout, `0` truncated docs, `0%` rò rỉ Điều).
  * `val_raft_v3.jsonl`: **`787` mẫu** (`9,78%` abstention).
* **Huấn luyện QLoRA (`notebooks/train_qwen_colab.ipynb`, `RUN_VERSION = 'v3'`):**
  * Cấu hình: `Qwen/Qwen2.5-7B-Instruct` 4-bit QLoRA (`r=16, lora_alpha=32`), Colab Pro L4 `bfloat16`, `group_by_length=True`, `max_seq_length=4096`.
  * Tiến độ thực đo: **`826` steps / `2.0` epochs** trong **`24.781` giây (`6 giờ 53 phút 01 giây`)**, `train_loss = 0.2525`, **`eval_loss` giảm đơn điệu qua cả 9 mốc từ `0.2971` (step 100) xuống `0.2476` (step 826)** — `0%` overfitting.

![Biểu đồ Ablation Study các chỉ số trọng tâm](../../assets/v3_ablation_main_metrics.png)
![Đánh đổi An toàn vs Từ chối nhầm](../../assets/v3_overrefusal_vs_abstention.png)
![So sánh External OOD và đường Eval Loss v2.1 vs v3.0](../../assets/v3_ood_and_loss_comparison.png)
![Đường hội tụ Loss của RAFT v3.0](../../assets/v3_loss_curve.png)

---

## 4. Phân tích Lỗi Chuyên sâu (`133` ca lỗi & `6/100` ca vượt rào `test_abstention_v3`)

Khi bóc tách thủ công `133` bản ghi trong `data/eval/stage9_error_analysis.jsonl` và `6` ca không từ chối trên `test_abstention_v3`, các sai số tách rõ thành **hai nhóm**: lỗi thực sự của mô hình và sai lệch do chuẩn đo / Gold cũ `v2.1`.

### 4.1. Nhóm A — Các lỗi thật của mô hình `RAFT v3.0`
1. **Từ chối nhầm do khoảng cách ngôn ngữ (*Lexical Gap False Refusal* — `31` ca):**
   * Phân bố thứ hạng chunk Gold trong Top-5 của `31` ca từ chối nhầm cho thấy **Rank #1 chiếm `16/31` ca (`51,6%`)**, chứng tỏ phần lớn lỗi không phải do *Lost-in-the-Middle* mà do câu hỏi dùng từ đời thường lệch mặt chữ với điều luật (ví dụ `"đăng ký kinh doanh"` vs `"đăng ký doanh nghiệp"`, `"biển thủ 20 tỷ"` vs `"tội phạm đặc biệt nghiêm trọng"`, `"xây thêm sân cho trường"` vs `"mô hình cơ sở giáo dục an toàn, khỏe mạnh"`).
2. **Nhầm điều/khoản kề nhau có cấu trúc gần giống nhau:**
   * *Nhầm đối tượng phương tiện (`NĐ 168/2024`)*: `forum_0349` hỏi bảo hiểm **xe máy** (`Đ18 K2 Điểm b`, `200k–300k`) nhưng mô hình trích nhầm `Đ19 K1` (`400k–600k`, dành cho **ô tô**); `ood_pub_0133` lùi xe trên cao tốc (`Đ6 K11 Điểm đ`, `30–40 triệu`) bị lệch xuống `Đ6 K10` (`20–22 triệu`).
   * *Nhầm khoản tăng nặng/điều kề trong BLHS 2015*: nhầm giữa `Đ263` và `Đ264`, hoặc giữa các Khoản trong `Đ188` (buôn lậu).
3. **Trộn khung hoặc ảo giác trần phạt tiền trên `test_broad_sanction` (`2/46` ca):**
   * `BLHS Đ277` (vi phạm điều khiển tàu bay): sinh trần phạt tiền `3.000.000.000 đồng` thay vì `100.000.000 đồng`.
   * `BLHS Đ366` (lợi dụng ảnh hưởng để trục lợi): ghép nhầm cụm `"phạt cải tạo không giam giữ đến 10 năm tù"` và nâng trần tiền phạt lên `100 triệu` (thực tế `50 triệu`).
4. **Bẫy truy xuất gần đúng từ khóa (*Near-Miss Retrieval Trap* — `6/100` ca `test_abstention_v3`):**
   * Khi câu hỏi ngoài phạm vi nhưng trùng từ khóa với một văn bản khác ngành trong Top-5, mô hình có xu hướng trả lời theo điều luật gần giống: `ABS_V3_049` (thẩm định giá → ghép tổ chức y khoa), `ABS_V3_061` (nhận con nuôi → áp `Đ654 BLDS` về thừa kế), `ABS_V3_037` (mua chung vé số → áp `Đ572 BLDS` hứa thưởng), `ABS_12` (tài sản trước hôn nhân → áp `Đ213 BLDS`), `ABS_V3_076` (CCCD thay hộ chiếu → áp `Đ51 K5 Luật Đầu tư 2025`), `ABS_V3_074` (2 mã số thuế → áp `Đ29 Luật Doanh nghiệp 2020`).

### 4.2. Nhóm B — Hiệu chỉnh bộ chấm & khác biệt với Gold cũ `v2.1`
1. **Hiệu chỉnh bộ chấm công bằng cho cả 3 mô hình (`src/eval/evaluate.py`):**
   * *Đồng bộ mẫu số `evaluate_numeric_factuality()`*: Kiểm tra trước xem văn bản nguồn thực sự chứa số tiền/án tù hợp lệ hay không trước khi kiểm tra `is_abstention()`, giúp cả `Base`, `RAFT v2.1` và `RAFT v3.0` dùng chung **100% cùng một mẫu số** (loại bỏ tình trạng câu không hỏi con số bị trừ điểm oan ở `test_real_public_v3` và `test_ood_external`).
   * *Mở rộng `extract_yes_no_label()`*: Nhận diện thêm câu kết luận tự nhiên tiếng Việt (*`"Đúng..."`*, *`"không đúng với quy định"`*, *`"bắt buộc phải"`*, *`"được coi là"`*, *`"thuộc phạm vi điều chỉnh"`*...) và cắt mệnh đề ngoại lệ cuối câu, giúp giảm đồng đều các nhãn `UNKNOWN` ở cả `Base` (`56 → 22`), `v2.1` và `v3.0`.
2. **Mở rộng khung hình phạt so với Gold đơn khoản `v2.1`:**
   * Nhiều ca gắn `numeric_mismatch` trên `test` thực chất do `RAFT v3.0` trả lời đúng toàn khung/mức tối đa của Điều nhờ học `Broad Sanction`, trong khi Gold `v2.1` trước đó chỉ trích 1 Khoản đơn lẻ (ví dụ `BLHS Đ359` mức cao nhất `20 năm` ở Khoản 4 vs Gold Khoản 3 `7–15 năm`; `BLHS Đ309` `20 năm/chung thân` Khoản 4 vs Gold Khoản 3; `BLHS Đ277`, `Đ285`).
3. **Trích dẫn điều luật thay thế hợp lệ (*Alternative Valid Citation*):**
   * Nhiều ca `missing_article_citation` (không đi kèm `false_refusal`) vẫn trả lời đúng pháp luật nhưng viện dẫn văn bản gốc/tương đương thay vì nghị định xử phạt (ví dụ dùng `Luật TTATGTĐB 2024 Đ59 K1` thay `NĐ 168 Đ18 K6` cho tuổi lái xe; `Đ58 K5` thay `Đ50 K2` về thẩm quyền trừ điểm GPLX; `BLHS Đ51 K3` thay `Đ84`; `BLDS Đ602` thay `Đ172`).
