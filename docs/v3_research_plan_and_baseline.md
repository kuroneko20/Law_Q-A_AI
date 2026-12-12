# Kế hoạch Nghiên cứu & So sánh Đối chứng: **Baseline Gốc (`v2.1`)** vs **Baseline Update (`v3.0`)**

> **Định hướng cốt lõi:** Tài liệu này đóng vai trò bản thiết kế chính thức cho giai đoạn nâng cấp chất lượng nghiên cứu của đồ án **Vietnam Legal AI (Hybrid RAG + RAFT QLoRA)**. Mọi cải tiến ở `v3.0` đều được thiết kế để **đối chứng định lượng trực tiếp (Ablation Study)** với **Baseline Gốc `v2.1`** trên cùng ranh giới chia Điều (`0% data leakage`), tối ưu ngân sách **Google Colab Pro (gói Google AI Pro)** và ưu tiên giá trị cho **Báo cáo Nghiên cứu**.

---

## PHẦN I — BASELINE GỐC (`v2.1` — Đã Đóng băng & Thực đo Đầy đủ)

Baseline Gốc (`v2.1`) là hệ thống hoàn chỉnh sau 8 giai đoạn (Stage 1 → Stage 8), được giữ nguyên đóng băng tại `data/dataset/{train,test,test_real_queries,test_multihop}.jsonl` và `models/qwen25_7b_legal_raft_lora/` để làm mốc đối chiếu chuẩn.

### 1.1. Kiến trúc & Dữ liệu Baseline Gốc (`v2.1`)

| Thành phần | Thông số Baseline Gốc (`v2.1`) |
| :--- | :--- |
| **Kho văn bản pháp luật (`legal_kb.jsonl`)** | **11 văn bản** cập nhật 2024–2025 · **2.614 Điều** · **5.501 chunks** (`476` Điều có chế tài, `220` Điều đa khoản). |
| **Bộ dữ liệu Hỏi–Đáp (`v2.1`)** | **6.997 mẫu** (`train`: 6.243 · `test`: 687 · `test_real_queries`: 26 · `test_multihop`: 41) · **100% độ phủ Điều** · **0% leakage**. |
| **Kiểm soát giọng con người** | Heuristic lọc `lexical_overlap < 55%` + 67 câu thật từ 6 người + 27,45% human-style + 12% ViLexNorm noise (chưa có bộ phân loại học máy/Agent kiểm chứng độ giống người). |
| **Loại câu hỏi chế tài** | Chủ yếu gắn với **1 Khoản đơn lẻ** (`fine_inquiry`, `prison_inquiry`), chưa có nhóm câu hỏi khái quát tổng hợp đủ chế tài toàn Điều (*"giết người bị gì?"*). |
| **Tầng Retrieval (Stage 6)** | `BAAI/bge-m3` (`FAISS IndexFlatIP`) + `BM25Okapi` + `RRF (k=60)` lấy Top-5 (chưa có Sibling-Clause Expansion cho câu hỏi khái quát toàn Điều). |
| **Đóng gói RAFT & Huấn luyện (Stage 7)** | `train_raft`: **5.929**, `val_raft`: **314** · tỷ lệ **`84%` Oracle : `16%` Abstention** · `Qwen2.5-7B-Instruct` 4-bit QLoRA (`r=16, alpha=32`, L4 `bf16`, `5h14m`, `best eval_loss = 0.2220`). |

### 1.2. Kết quả Thực đo Baseline Gốc (`v2.1` — `bf16` gốc + PEFT LoRA, `n = 810` mẫu)

| Chỉ số đánh giá (Stage 8) | **Base `Qwen2.5-7B`** | **Baseline Gốc `v2.1` (RAFT)** | Delta vs Base | Nhận xét trung thực |
| :--- | :---: | :---: | :---: | :--- |
| **Retrieval `Chunk R@5` (`test` / `test_real` / `multihop Full-Ev`)** | — | `95,92%` / `84,62%` / `36,59%` | — | Mạnh ở single-hop, nghẽn ở multi-hop. |
| **IRAC 3-Part Compliance (`810` mẫu)** | `99,42%` *(OOS `70%`)* | **`100,00%`** | `+0,58%` | Chuẩn tuyệt đối trên cả 5 lát cắt. |
| **Clean Output & Year-Glitch (`810` mẫu)** | `99,85%` (`1` CJK) | **`100,00%` (`0` lỗi)** | `+0,15%` | Xóa sạch lỗi vỡ năm từ 4-bit Unsloth. |
| **Yes/No Macro-F1 / Acc (`test` full-hit, n=274)** | `79,46%` / `75,18%` | **`89,47%` / `86,13%`** | `+10,01%` | Đạt chuẩn ALQAC Task 2. |
| **Numeric Factuality (`test` full-hit, n=132)** | `70,45%` | **`85,61%`** | `+15,16%` | Vượt mạnh Base nhưng bị trừ oan ở câu không chỉ định Khoản. |
| **Exact Statute+Year (`test` full-hit, n=659)** | `91,35%` | `89,38%` | `-1,97%` | Kéo nhẹ xuống do `5,31%` False Refusal. |
| **True Abstention (`test_abstention`, n=30)** | `50,00%` | **`100,00%`** | `+50,00%` | Không bịa luật ngoài phạm vi. |
| **False Refusal (`test` / `test_real` full-hit)** | `0,61%` / `0,00%` | `5,31%` / **`40,00%`** | `+4,70%` / `+40%` | **Điểm yếu lớn nhất cần khắc phục ở `v3.0`.** |

### 1.3. Ba Giới hạn Cốt lõi của Baseline Gốc (`v2.1`)
1. **Over-Refusal trên ngôn ngữ đời thường (`40%` trên `test_real`):** Tỷ lệ `16%` Abstention trong `train_raft` khiến mô hình hình thành *shortcut* từ chối khi gặp câu hỏi khẩu ngữ ngắn có *lexical overlap* thấp.
2. **Thiếu năng lực tổng hợp chế tài khái quát toàn Điều:** Câu hỏi đời thực (*"giết người bị gì?"*, *"vượt đèn đỏ bị phạt sao?"*) đòi hỏi nêu đầy đủ cả phạt tiền, mọi khung phạt tù và hình phạt bổ sung, trong khi dữ liệu `v2.1` chủ yếu bám theo từng Khoản đơn lẻ.
3. **Thiếu thước đo định lượng độ tự nhiên & thiếu tập OOD công khai:** Chưa có mô hình kiểm định *Human-Likeness* giải thích được (Explainable Verifier), quy mô `test_real` (`26` câu) còn nhỏ và chưa có kiểm chứng chéo trên tập câu hỏi pháp lý công khai ngoài dự án (Zalo/ALQAC).

---

## PHẦN II — BASELINE UPDATE (`v3.0` — Kế hoạch Nâng cấp Nghiên cứu)

### 2.1. Bảng So sánh Thiết kế `v2.1` (Gốc) vs `v3.0` (Update)

| Chiều nâng cấp | Baseline Gốc (`v2.1`) | Baseline Update (`v3.0`) | Mục tiêu định lượng / Đóng góp nghiên cứu |
| :--- | :--- | :--- | :--- |
| **Option 4 — Câu hỏi khái quát chế tài** | Không có lớp dữ liệu toàn Điều; Retrieval lấy Top-5 đơn thuần. | Sinh **`~350–400` mẫu `broad_sanction_inquiry`** (tổng hợp đủ phạt tiền + mọi khung phạt tù + hình phạt bổ sung toàn Điều) + **Sibling-Clause Expansion** (`expand_siblings=True`) trong `retriever.py`. | Giải quyết triệt để câu hỏi *"tội X bị gì?"*; lập thêm tập test `test_broad_sanction.jsonl` (`0%` rò rỉ Điều). |
| **Option 1 — Kiểm định giọng con người** | Chỉ lọc ngưỡng `lexical_overlap < 55%`. | **Hybrid Human-Likeness Verifier 2 tầng:** Tầng 1 **Decision Tree (`max_depth=4`, 8 features định lượng, 5-fold Stratified CV)** + Tầng 2 **LLM Critic Agent** tự viết lại cho vùng xám (`0.35 < p < 0.75`). | Xuất biểu đồ **Decision Tree + Feature Importance + CV F1/AUC** đưa thẳng vào báo cáo; lọc 100% câu hỏi mới sinh. |
| **Option 3 — Tình huống & Nguồn công khai** | `67` câu thật (`26` test_real) + `30` câu abstention tự soạn. | Script thu thập & làm sạch PII từ nguồn công khai hợp lệ (Hugging Face public Vietnamese Legal/Community QA & nguồn mở), chỉ giữ câu hỏi → **Scope Routing** → tái sinh đáp án chuẩn luật 2024–2025. | Nâng `test_real_v3` lên **`~100` câu**, `test_abstention_v3` lên **`~80–100` câu**, re-fit Decision Tree trên `~300+` câu thật. |
| **Option 2 — Định vị & OOD Benchmark** | Chỉ đánh giá trên tập tự sinh. | Lập **External OOD Benchmark** (~`100–150` câu lọc từ bộ pháp lý công khai còn hiệu lực) + bảng đối chiếu toàn diện với Zalo Legal / ALQAC / QA crawl web. | Chứng minh khả năng tổng quát hóa ngoài phân phối (OOD) trong báo cáo nghiên cứu. |
| **Calibration RAFT & Tối ưu Colab Pro** | `16%` Abstention · `packing=False` không bucketing (`5h14p` L4). | Hạ **Abstention xuống `10%`** + tăng mật độ Oracle khẩu ngữ/khái quát + bật **`group_by_length=True`** (giảm ~40–50% thời gian & CU trên L4 xuống ~`2h30–3h`). | Giảm `False Refusal` trên `test_real` từ **`40%` → `< 12%`**, giữ `True Abstention >= 95%`, nâng `Numeric Factuality >= 90%`. |
| **Option 5 *(Optional)*** | `11` bộ luật (`5.501` chunks). | Chỉ mở rộng thêm **Bộ luật Lao động 2019** & **Luật Hôn nhân và Gia đình 2014** *sau khi* Chặng 1–3 chứng minh vượt trội `v2.1`. | Mở rộng phạm vi dân sinh (tùy chọn theo tiến độ). |

---

### 2.2. Trình tự Pipeline Nâng cấp `Dataset v3.0` (Đã chuẩn hóa theo thứ tự phụ thuộc dữ liệu)

```mermaid
flowchart LR
    S1["Bước 1 (Chặng 2A) [ĐÃ XONG]<br/>Crawl công khai HF Hub<br/>Lọc PII + NFC + Anti-SEO<br/>740 câu (440 TVPL + 300 Zalo/ALQAC)"] --> S2["Bước 2 (Chặng 2A) [ĐÃ XONG]<br/>Huấn luyện Decision Tree v3.0<br/>Cân bằng 67+100 vs 334 (n=501)<br/>CV Acc 86.23% | Prec 82.67%"]
    S2 --> S3["Bước 3 (Chặng 2B) [KẾ TIẾP]<br/>1) Sinh broad_sanction_inquiry (432 Điều)<br/>2) Triage & sinh IRAC 2024-2025 cho<br/>câu công khai In-Scope + lập OOD/Abstention<br/>(Tất cả lọc qua Verifier v3.0)"]
    S3 --> S4["Bước 4 (Chặng 3) [KẾ HOẠCH]<br/>Hợp nhất Dataset v3.0 (0% Leakage)<br/>RAFT 10% Abstention + Re-train L4<br/>Ablation Study: Base vs v2.1 vs v3.0"]
    S4 -. Optional .-> S5["Bước 5 (Chặng 4)<br/>Mở rộng luật dân sinh<br/>(Lao động 2019, Hôn nhân 2014)"]
```

#### Bước 1 & Bước 2 (Chặng 2A) — Thu thập Nguồn Công khai & Re-fit Decision Tree Verifier `v3.0` `[ĐÃ HOÀN THÀNH]`
- **Lý do đặt lên đầu:** Huấn luyện bộ kiểm định giọng người (`Decision Tree`) trên tập đa nguồn **trước** khi sinh dữ liệu mới để tránh thiên lệch đặc trưng và không phải lọc lại 2 lần.
- **Kết quả thực đo `src/curation/crawl_public_queries.py`:**
  - Kéo & lọc chuẩn hóa **Unicode NFC + Anti-SEO + PII Scrubbing** từ 3 nguồn công khai HF Hub (`0` trùng với `7.001` câu `v2.1`):
    - `phamson02/tuvanphapluat`: **`440` câu** (`365` `in_scope_candidate`, **`75` `out_of_scope_candidate`** phủ đủ 6 lĩnh vực BHXH, Hôn nhân, Lao động, Đất đai, Thuế, Cư trú).
    - `GreenNode/zalo-ai-legal-text-retrieval-vn` (`180`) + `another-symato/VMTEB-ALQAC-retrieval` (`120`): **`300` câu** cho **External OOD Benchmark** (`289` in-scope candidate, `11` OOS).
- **Thí nghiệm So sánh 3 Cấu hình Decision Tree (`src/curation/human_likeness_verifier.py` — 5-Fold Stratified CV):**

  | Cấu hình tập huấn luyện Decision Tree | `n` (Human / AI) | CV Accuracy | Precision | Recall | F1 | ROC-AUC | Audit `test_real` (`mean_p`) | Top Đặc trưng |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
  | Bản Alpha (chỉ 6 cộng tác viên) | `201` (`67 / 134`) | `84,58%` | `74,32%` | `82,09%` | `0,7801` | `0,8933` | `0,855` | `colloquial_pronoun (67,4%)` *(hơi lệch)* |
  | Bản Không cân bằng (`67 + 260` TVPL) | `981` (`327 / 654`) | `81,96%` | `72,73%` | `73,39%` | `0,7306` | `0,8411` | `0,709` | `lexical_overlap (72,0%)`, `pronoun (0%)` |
  | **Bản Cân bằng `v3.0` (`67 + 100` TVPL) [CHỌN]** | **`501` (`167 / 334`)** | **`86,23%`** | **`82,67%`** | `74,25%` | **`0,7823`** | **`0,8887`** | **`0,839`** | **`overlap (69,5%)` · `word_count (19,1%)` · `statute_ref (8,5%)` · `pronoun (2,9%)`** |

  - Xuất 2 biểu đồ bản chuẩn `v3.0`: [`docs/assets/human_verifier_decision_tree.png`](./assets/human_verifier_decision_tree.png) và [`docs/assets/human_verifier_feature_importance.png`](./assets/human_verifier_feature_importance.png).

#### Bước 3 (Chặng 2B) — Sinh Dữ liệu Khái quát Chế tài & Gán nhãn Tình huống Công khai / OOD `[KẾ TIẾP]`
- **3.1. Chạy `src/curation/generate_broad_sanctions.py`** (đã code & kiểm thử sẵn, kèm **Sibling-Clause Expansion** trong `retriever.py`) đi qua **Decision Tree `v3.0` bản cân bằng (`n=501`) + Critic Agent** cho `432` Điều chế tài (`386` train + `46` test, `0%` rò rỉ Điều).
- **3.2. Gán nhãn & Tái sinh đáp án 2024–2025 cho tập công khai (`public_candidates_routed.jsonl` & `external_ood_candidates.jsonl`):**
  - **In-Scope Scenarios:** Lọc qua Hybrid Retrieval + Gemini Triage xác nhận khớp đúng Điều luật 2024–2025 trong `legal_kb.jsonl`, sinh câu trả lời IRAC mới nhất (`100%` Numeric Grounding), chia đúng theo bảng Điều `v2.1` → bổ sung vào `scenario_train.jsonl` và nâng `test_real_v3.jsonl` lên `~80–100` câu.
  - **Real Abstention (`test_abstention_v3.jsonl`):** Gộp `30` câu gốc + `~70` câu `out_of_scope_candidate` thật từ TVPL/Zalo → **`~100` câu Abstention thực tế**.
  - **External OOD Benchmark (`test_ood_external.jsonl`):** Lọc `~100–150` câu từ Zalo Legal & ALQAC khớp văn bản còn hiệu lực trong 11 bộ luật để đánh giá tổng quát hóa độc lập.

#### Bước 4 (Chặng 3) — Hợp nhất `Dataset v3.0`, Tái huấn luyện Calibrated RAFT & Ablation Study `[KẾ HOẠCH]`
- Hợp nhất `v2.1` + `v3_staging` thành bản `v3.0` (giữ nguyên 100% ranh giới Điều Train/Test), encode query embeddings mới trên Colab (`ENCODE_KB=False`, `< 1 phút`).
- Đóng gói `train_raft_v3.jsonl` với tỷ lệ **Abstention `10%`** (thay vì `16%`), bật **`group_by_length=True`** trong `notebooks/train_qwen_colab.ipynb` để rút ngắn thời gian L4 xuống ~`2h30–3h`.
- Chạy đánh giá đối chứng **3 chiều: `Base Qwen2.5-7B` vs `RAFT v2.1` vs `RAFT v3.0`** trên toàn bộ 6 lát cắt (`test`, `test_real_v3`, `test_multihop`, `test_broad_sanction`, `test_abstention_v3`, `test_ood_external`) và tổng hợp bảng + biểu đồ Ablation Study vào `docs/stage9_v3_ablation_report.md`.

#### Bước 5 (Chặng 4) — Mở rộng Corpus Luật Dân sinh (`Option 5`) `[OPTIONAL]`
- Chỉ kích hoạt sau khi Bước 4 đạt mục tiêu định lượng: nạp thêm **Bộ luật Lao động 2019** (`45/2019/QH14`) & **Luật Hôn nhân và Gia đình 2014** (`52/2014/QH13`).

---

### 2.3. Bảng Theo dõi Thực đo Ablation Study (`Base` vs `Baseline Gốc v2.1` vs `Baseline Update v3.0`)

*(Sẽ được điền dần sau từng bước và chốt hoàn chỉnh ở Bước 4)*

| Chỉ số Nghiên cứu | Base `Qwen2.5-7B` | Baseline Gốc (`v2.1`) | Mục tiêu `v3.0` | Thực đo `v3.0` |
| :--- | :---: | :---: | :---: | :---: |
| **Human-Likeness Verifier (5-fold CV Acc / Prec / F1 / AUC)** | — | *(chưa có)* | `≥ 85% / ≥ 0.78 / ≥ 0.88` | **ĐÃ ĐẠT (`n=501`): `86,23% / 82,67% / 0,782 / 0,889`** ✅ |
| **IRAC 3-Part & Clean Output (0 CJK/Glitch)** | `99,42%` | `100,00%` | `100,00%` | *(chạy Chặng 3)* |
| **Yes/No Macro-F1 (`test` full-hit)** | `79,46%` | `89,47%` | `≥ 90,0%` | *(chạy Chặng 3)* |
| **Numeric Factuality (`test` full-hit)** | `70,45%` | `85,61%` | `≥ 90,0%` | *(chạy Chặng 3)* |
| **Broad Sanction Completeness (`test_broad_sanction`)** | *(đo Chặng 3)* | *(đo Chặng 3)* | `≥ 85,0%` | *(chạy Chặng 3)* |
| **False Refusal (`test_real` full-hit — thấp hơn = tốt hơn)** | `0,00%` | `40,00%` | **`< 12,0%`** | *(chạy Chặng 3)* |
| **True Abstention (`test_abstention_v3`)** | `50,00%` | `100,00%` | **`≥ 95,0%`** | *(chạy Chặng 3)* |
| **External OOD Benchmark (Zalo/ALQAC)** | *(đo Chặng 3)* | *(đo Chặng 3)* | Vượt Base & `v2.1` | *(chạy Chặng 3)* |
