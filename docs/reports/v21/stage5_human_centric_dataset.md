# Pipeline I — Stage 5: Chuẩn hóa Ngôn ngữ Con người, Thẩm định Câu trả lời & Xuất bản Dataset v2.1

Tài liệu này tổng hợp **đầy đủ và duy nhất** toàn bộ quy trình, cơ sở học thuật, kiến trúc mã nguồn (`src/curation/*`), kết quả thẩm định tay **Human Spot-Check 50 mẫu**, quá trình **đánh giá & vá 4 lỗi hệ thống phần trả lời**, và chuẩn đóng gói **Dataset v2.1 (`6.997` dòng / `6.993` `qa_id` duy nhất)** phục vụ xuất bản lên **Hugging Face Hub** và huấn luyện ở **Pipeline II (Stage 6–8)**.

---

## 1. Động lực Thực chứng: 4 Giới hạn của Bản v1.0 sau Stage 4

Sau khi Stage 4 đạt **100% độ phủ `2.614/2.614` Điều** (`6.519` mẫu Q&A, `0%` leakage, `100%` IRAC & Numeric Grounding), kiểm định định lượng sâu bộc lộ 4 giới hạn thực tế so với ngôn ngữ hỏi đáp ngoài đời sống:

| Hạng mục kiểm định | Thực trạng v1.0 | Hạn chế thực tế | Giải pháp triển khai ở Stage 5 (v2.1) |
| :--- | :--- | :--- | :--- |
| **1. Cross-Register Lexical Mismatch** | `Mean Lexical Overlap = 76,4%` *(100% synthetic)* | Câu hỏi trùng quá nhiều từ vựng với `raw_text`, khiến `BM25-only` đạt `93,90%` (cao giả tạo so với truy vấn thực tế ~65–75% của Zalo Legal). | Thu **67 câu thật từ 6 cộng tác viên** (ẩn `raw_text`), mở rộng Low-Overlap `< 55%` + chuyển giọng hàng loạt với **Per-Article Balanced Guard** + **12% nhiễu ViLexNorm** trên train. |
| **2. Thiếu câu hỏi Đa điều luật** | `100%` Single-Hop (`0` Multi-Hop) | Chưa phủ các tình huống thực tế nối chéo 2 văn bản (Luật ↔ Nghị định, Hành chính ↔ Hình sự). | Bổ sung **326 mẫu Multi-Hop** (`285` train + `41` `test_multihop`) với `evidence_chunk_ids` gồm $\ge 2$ chunks và trích dẫn đủ cả 2 Điều. |
| **3. Thiếu Thẩm định Con người & Lỗi câu trả lời** | `0` mẫu chấm tay | Kiểm định rule-based chưa phát hiện được các lỗi tinh vi ở phần `short_answer` và format câu trả lời. | Dựng giao diện offline chấm tay **50 mẫu phân tầng** (`spot_check_50_viewer.html`) → phát hiện & vá dứt điểm **4 lỗi hệ thống phần trả lời** trên toàn bộ 6.997 mẫu. |
| **4. Hạt sạn tự quy chiếu mờ** | `7 / 6.519` mẫu (`0,11%`) | Một số câu còn cụm mờ (*"tội này"*, *"quy định này"*). | Làm sạch triệt để xuống **`0`** mẫu tự quy chiếu mờ. |

---

## 2. Cơ sở Học thuật Tham chiếu

Stage 5 kế thừa trực tiếp 6 nhóm công trình nghiên cứu đã công bố chính thức:

| Công trình / Dataset | Công bố | Ứng dụng cụ thể trong Stage 5 |
| :--- | :--- | :--- |
| **ViLexNorm** (*Thanh-Nhi Nguyen, Kiet Van Nguyen — UIT*) | EACL 2024 (`arXiv:2401.16403`) | Thiết kế **Dual-View** (`question_raw` giữ nguyên typo/nhầm dấu + `question` chỉ sửa lỗi gõ rõ ràng, **bảo toàn 100% khẩu ngữ**); mô phỏng có kiểm soát nhiễu bề mặt trên **12%** tập `train.jsonl` (`0%` trên test). |
| **Which Works Best for Vietnamese? (`CSConDa` / `EduCoQA`)** (*Long S. T. Nguyen, Tho T. Quan et al.*) | ACL Anthology | Đo lường và thu hẹp *Cross-Register Lexical Mismatch* & câu hỏi *underspecified* giữa ngôn ngữ người dùng với văn bản quy phạm. |
| **VlogQA** (*Thinh Ngo, Kiet Nguyen — NLP@UIT*) & **Zalo Legal Retrieval** | ACL Anthology / Zalo AI | Học 6 đặc trưng khẩu ngữ đời thường tiếng Việt (lược chủ ngữ, đại từ thân mật *tui, ông kia, bên đó*, tiểu từ tình thái *vậy, sao, bị gì*, từ dân dã *bằng lái, vay xã hội đen, độn giá*). |
| **LegalBench & LegalBench-RAG** (*Guha et al.*; *Pipitone & Alami*) | NeurIPS 2023, `arXiv:2408.10343` | Chuẩn hóa lập luận 3 phần **IRAC** và cấu trúc đa bằng chứng `evidence_chunk_ids` (`multi_hop`). |
| **ALQAC / Natural Questions** (*Kwiatkowski et al., Google*) | TACL 2019 / ALQAC | Quy tắc **Direct Answer Alignment**: `short_answer` phải trả lời trực diện đúng loại thực thể câu hỏi yêu cầu (*Ai / Gồm những gì / Trường hợp nào / Có–Không / Mức phạt*), không né tránh bằng số Điều. |
| **LIMA / AlpaGasus / DEITA** | NeurIPS 2023 / ICLR 2024 | Lọc nhiễu nghiêm ngặt kết hợp thẩm định mẫu nhỏ của con người (*Human Spot-Check*) và bảo vệ độ phủ (*Per-Article Balanced Guard*). |

---

## 3. Kiến trúc End-to-End 5 Bước của Stage 5 (`src/curation/`)

```mermaid
flowchart TD
    S4["Dataset cơ sở v1.0 (Stage 4)<br/>6.519 Q&A | 100% Điều | Overlap 76.4%"] --> B1["Bước 1: Human-in-the-Loop Kit<br/>prepare_human_kit.py + generate_gforms_script.py<br/>7 gói Google Forms 1-Link Router (ẩn raw_text)"]
    B1 --> H["6 Cộng tác viên thực tế<br/>67 câu hỏi đời thường (Overlap = 49.8%)"]
    H --> B2["Bước 2: Triage, Low-Overlap & Multi-Hop<br/>upgrade_dataset.py<br/>• 57 QA thật + 10 style exemplars<br/>• Low-Overlap < 55% + 326 Multi-Hop<br/>• Dọn 7 câu tự quy chiếu mờ"]
    B2 --> B3["Bước 3: Humanization & ViLexNorm Noise<br/>humanize_dataset.py<br/>• Per-Article Balanced Guard (100% Điều giữ >=1 câu sạch)<br/>• 27.45% train human-style + 12.0% ViLexNorm noise"]
    B3 --> B4["Bước 4: Human Spot-Check & Answer Polishing<br/>build_spot_check_ui.py -> chấm tay 50 mẫu (94% Pass+Minor)<br/>polish_answers.py -> vá 4 lỗi hệ thống trên 6.997 mẫu"]
    B4 --> B5["Bước 5: Đóng gói & Xuất bản v2.1<br/>export_hf_dataset.py<br/>21 cột Arrow đồng nhất | 4 splits qa + corpus | cc-by-nc-4.0"]
```

---

## 4. Chi tiết Triển khai & Kết quả từng Bước

### Bước 1 — Thu thập Câu hỏi Thật Không "Mớm Từ" (`prepare_human_kit.py`, `generate_gforms_script.py`)
* **Thiết kế ẩn `raw_text`:** Chọn **84 tình huống thực tế** (64 đơn điều luật + 20 cặp đa điều luật có cosine similarity `BAAI/bge-m3` $\ge 0.68\text{–}0.72$), chỉ hiển thị tóm tắt đời thường và khung phạt, **cố tình ẩn văn bản luật gốc** để người đặt câu hỏi không bị sao chép từ vựng hàn lâm.
* **Chống rò rỉ ngay từ khâu chia đề:** Gắn nhãn cứng `split_origin` (`train_seed` vs `test_benchmark`) theo cấp Điều ngay từ lúc tạo kit.
* **7 gói đa lĩnh vực + Google Forms 1-Link Round-Robin Router:** Chia thành `pack_01..07_mixed` (12 câu/gói trộn 4 lĩnh vực, không bắt buộc trả lời hết) và tự động sinh file Apps Script (`data/human_review/packs/create_google_forms.gs`) có `doGet()` + `LockService` chia đều 7 form qua đúng 1 đường link duy nhất.

### Bước 2 — Thẩm định Câu hỏi Người dùng, Mở rộng Low-Overlap & Multi-Hop (`upgrade_dataset.py`)
* **Kết quả Pha 2A (`data/human_review/human_queries_triage_report.json`):**
  * Thu được **67 câu thật từ 6 cộng tác viên** (`Mean Lexical Overlap = 49,8%` thô / `52,55%` trên `test_real_queries`).
  * Phân loại chuẩn **ViLexNorm Dual-View**: **44** `on_topic`, **13** `partial_topic`, **9** `off_topic`, **1** `demoted_to_style_only` → tách sạch thành **57 mẫu QA hợp lệ** (`26` vào `test_real_queries.jsonl` + `31` vào `train.jsonl`) và **10 câu `style_exemplars_only`** (không gán ép vào `chunk_id` sai để bảo vệ ground-truth Retrieval, nhưng giữ lại dạy văn phong khẩu ngữ).
  * Sửa lỗi gõ phím nhẹ (giữ nguyên khẩu ngữ) cho **3 câu**: `Mecedes → Mercedes`, `đèn nhá → đèn nháy`, `đẩy đủ → đầy đủ`.
* **Pha 2B–2D:** Mở rộng **Few-Shot Low-Overlap (`< 55%`)** học từ 31 `train_seed` + 10 `style_exemplars_only` (tuyệt đối không chạm 26 câu test), sinh **326 mẫu Multi-Hop** liên kết cặp Điều cùng split (`285` train + `41` `test_multihop`), và làm sạch **7/7** câu tự quy chiếu mờ xuống `0`.

### Bước 3 — Chuyển giọng Hàng loạt có Bảo vệ Độ phủ & Nhiễu ViLexNorm (`humanize_dataset.py`)
* **Per-Article Balanced Guard:** Khi chuyển giọng câu hỏi sang văn phong đời thường (5 khung hỏi phổ biến + từ vựng dân dã), thuật toán chỉ chuyển tối đa 50% số câu trên mỗi Điều có $\ge 2$ câu hỏi và **bảo đảm 100% (`2.354 / 2.354`) Điều trong tập train luôn giữ ít nhất 1 câu sạch dùng thuật ngữ pháp lý chính xác** (như *"giấy phép lái xe"* bên cạnh *"bằng lái"*).
* **Kết quả trên `train.jsonl` (`6.243` mẫu):**
  * **`1.714` mẫu (`27,45%`)** mang văn phong con người (`1.318` `human_style_paraphrased` + `365` `human_style_expanded` + `31` `human_authored`).
  * **`749` mẫu (`12,0%`)** được bơm có kiểm soát nhiễu bề mặt **ViLexNorm** (viết tắt thông dụng `ko / đc / đg`, thiếu dấu nhẹ) kèm lưu bản gốc sạch ở `question_clean`; tập test giữ **0%** nhiễu nhân tạo.

---

## 5. Đánh giá Chất lượng Câu trả lời & Vá 4 Lỗi Hệ thống (`build_spot_check_ui.py` & `polish_answers.py`)

Đây là khâu kiểm định độc lập then chốt giúp nâng chất lượng phần trả lời từ bản v2.0 lên **v2.1**.

### 5.1. Kết quả Thẩm định tay Độc lập 50 mẫu (`data/human_review/spot_check_50_scored.csv`)
Sử dụng giao diện HTML 2 cột offline (`spot_check_50_viewer.html` — đối chiếu trực tiếp câu hỏi, `short_answer`, `answer` 3 phần IRAC với `raw_text` gốc), tác giả đã chấm tay toàn bộ **50 mẫu phân tầng từ `test.jsonl`**:

| Mức đánh giá | Số mẫu | Tỷ lệ | Phân rã theo loại câu hỏi (`by_question_type`) |
| :--- | :---: | :---: | :--- |
| **`PASS`** (Chính xác hoàn toàn) | **41** | **82,0%** | `yes_no`: 20 · `statute_lookup`: 13 · `fine_inquiry`: 4 · `prison_inquiry`: 4 |
| **`MINOR`** (Đúng luật, góp ý trình bày/short_answer) | **6** | **12,0%** | `statute_lookup`: 4 · `prison_inquiry`: 2 |
| **`FAIL`** (Sai lệch logic hoặc lệch loại đáp án ngắn) | **3** | **6,0%** | `statute_lookup`: 2 · `yes_no`: 1 |
| **Tổng đạt (`PASS + MINOR`)** | **47 / 50** | **94,0%** | Theo lĩnh vực: Hình sự–Dân sự `34/34` (`100%`), Giao thông `5/6`, Kinh tế `7/8`, Y tế `1/2`. |

### 5.2. Chẩn đoán Nguyên nhân gốc từ 9 ghi chú chấm tay (`3 FAIL` + `6 MINOR`)
Phân tích chi tiết các ghi chú của người chấm trong `spot_check_50_scored.csv` và quét toàn bộ **6.997 mẫu** chỉ ra **4 lỗi hệ thống có quy luật** (không phải lỗi ngẫu nhiên rời rạc):

1. **Lỗi lệch loại đáp án ngắn (*Direct Answer Misalignment* — gặp ở `SC_03`, `SC_24`, `SC_41`, `SC_49`):**
   * Nhiều câu `statute_lookup` hỏi nội dung cụ thể (*"Ai chịu trách nhiệm..."*, *"Quyền hạn gồm những gì?"*, *"Các trường hợp bị thu hồi gồm những gì?"*), nhưng `short_answer` lại trả về số Điều (*"Điều 109 Khoản 4"*) và dòng `**Kết luận:**` né tránh (*"Được quy định tại Điều X"*).
   * Quét toàn tập phát hiện **252 mẫu** gặp lỗi này ở `short_answer` (trong đó **132 mẫu** bị né tránh cả ở dòng `**Kết luận:**`).
2. **`short_answer` bị rỗng (`""`):**
   * Quét toàn tập phát hiện **116 mẫu** (tập trung ở nhóm mở rộng) chưa điền `short_answer`.
3. **Lỗi gãy dòng ngay sau tiêu đề Markdown (`**Kết luận:**\n`, `**Căn cứ pháp lý:**\n`, `**Giải thích:**\n`):**
   * Quét toàn tập phát hiện **325 mẫu** bị xuống dòng thừa sau dấu `:**`, làm lệch định dạng chuẩn 3 dòng IRAC khi đóng gói huấn luyện RAFT.
4. **Rác số chú thích cuối dòng (`. 1`, `. 2`) từ văn bản nguồn:**
   * Quét toàn tập phát hiện **277 mẫu** dính số footnote đơn lẻ sau dấu chấm cuối câu.

*(Ngoài ra ghi nhận 1 ca đơn lẻ về ngữ nghĩa biên ở `SC_06` — Điều 18 Khoản 1 NĐ 168 quy định phạt cảnh cáo chứ không phạt tiền đối với người từ đủ 14 đến dưới 16 tuổi lái mô tô — và 2 ca góp ý độ chi tiết giải thích ở `SC_11`, `SC_14`.)*

### 5.3. Giải pháp 2 Tầng của `src/curation/polish_answers.py` & Kết quả Trước / Sau

`polish_answers.py` chạy 2 tầng kiểm soát chặt (có checkpoint & hậu kiểm **100% Numeric Grounding** — không làm sai lệch bất kỳ con số tiền phạt / án tù nào):
* **Tầng 1 (Deterministic CPU — 0 API):** Gộp liền các dòng bị ngắt sai sau tiêu đề IRAC; dọn rác footnote `. 1` / `. 2` bằng regex bảo vệ tuyệt đối số tiền (`18.000.000`), năm tù và số Điều/Khoản.
* **Tầng 2 (Micro-batch Gemini Structured Outputs — ~31 requests cho 368 mẫu):** Điền chuẩn `short_answer` cho 116 mẫu rỗng và viết lại trực diện `short_answer` + dòng `**Kết luận:**` cho 252 mẫu `statute_lookup` bị lệch loại đáp án theo chuẩn *ALQAC / Natural Questions*.

| Lỗi hệ thống phần trả lời (trên toàn bộ 6.997 mẫu) | Trước (`v2.0`) | Sau (`v2.1`) | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| 1. `short_answer` bị rỗng (`""`) | `116` | **`0`** | **Giảm 100,0%** |
| 2. Rác số footnote cuối dòng (`. 1`, `. 2`) | `277` | **`0`** | **Giảm 100,0%** |
| 3. Lỗi gãy dòng sau tiêu đề IRAC (`:**\n`) | `325` | **`0`** | **Giảm 100,0%** |
| 4. `statute_lookup` hỏi nội dung nhưng `short_answer` trả số Điều | `252` | **`23`** *(câu hỏi gốc hỏi tên văn bản/điều)* | **Giảm 90,9%** |
| Numeric Grounding & 3-part IRAC sau hậu kiểm | `100,0%` | **`100,0%`** | Bảo toàn nguyên vẹn |

#### Ví dụ thực tế đã được vá sạch từ chính các mẫu bị gắn cờ ở `spot_check_50`:
* **`SC_41` (`FAIL → PASS`)** — *Câu hỏi:* *"Ai chịu trách nhiệm công bố thông tin định kỳ của doanh nghiệp?"*
  * **Trước:** `short_answer` ghi số Điều (`Điều 109, Khoản 4`).
  * **Sau (`v2.1`):** `short_answer` = *"Người đại diện theo pháp luật hoặc người được ủy quyền công bố thông tin, trong đó người đại diện theo pháp luật chịu trách nhiệm chính."*
* **`SC_49` (`FAIL → PASS`)** — *Câu hỏi:* *"Quyền hạn của người hành nghề khám chữa bệnh gồm những gì?"*
  * **Trước:** `short_answer` chỉ ghi `Điều 39`.
  * **Sau (`v2.1`):** `short_answer` = *"Hành nghề đúng phạm vi, quyết định chẩn đoán và phương pháp chữa bệnh, làm việc tại nhiều cơ sở theo đăng ký và tham gia tổ chức nghề nghiệp."*
* **`SC_03` (`MINOR → PASS`)** — *Câu hỏi:* *"Các trường hợp bằng lái xe bị thu hồi gồm những gì?"*
  * **Trước:** `short_answer` chỉ ghi `Điều 62, Khoản 5`.
  * **Sau (`v2.1`):** `short_answer` = *"Khi không đủ điều kiện sức khỏe, bằng được cấp sai quy định hoặc quá thời hạn tạm giữ/hết thời hiệu thi hành quyết định xử phạt."*

---

## 6. Chuẩn Schema v2.1 & Đóng gói Hugging Face (`export_hf_dataset.py`)

Bộ dữ liệu hoàn thiện tại `data/dataset/` và đóng gói tại `data/hf_export/` theo giấy phép **`cc-by-nc-4.0`** gồm **2 configs**:
1. **Config `qa` (`default: true`, 4 splits dùng chung đúng 21 cột PyArrow đồng nhất 100%):**
   * `qa/train.jsonl` (**6.243** mẫu)
   * `qa/test.jsonl` (**687** mẫu)
   * `qa/test_real_queries.jsonl` (**26** mẫu câu hỏi thật từ 6 cộng tác viên)
   * `qa/test_multihop.jsonl` (**41** mẫu đa điều luật)
   * *(Tổng 6.997 dòng / 6.993 `qa_id` duy nhất vì 4 câu hỏi thật đa điều luật được đánh giá có chủ đích ở cả lát cắt `test_real_queries` và `test_multihop`.)*
   * **21 cột chuẩn Arrow:** `qa_id`, `chunk_id`, `evidence_chunk_ids` (`list[str]`), `law_name`, `so_hieu`, `linh_vuc`, `article_number`, `dieu_so`, `khoan_so`, `hop_type`, `question_type`, `answer_type`, `query_style`, `query_origin`, `lexical_overlap` (`float`), `surface_noise_applied` (`bool`), `question`, `question_clean` (luôn là chuỗi sạch), `question_raw` (nguyên văn người gõ hoặc `""` để tránh lỗi Arrow `null`-vs-`string`), `short_answer`, `answer`.
   * Các trường nội bộ (`annotator_id`, `alignment`, `split_origin`, `question_original`) được loại bỏ khỏi bản công khai.
2. **Config `corpus` (`corpus/corpus.jsonl` — 5.501 chunks, 18 cột):** Chuẩn hóa 100% tên luật có dấu theo `src/common/constants.py`.

---

## 7. Bảng Tổng kết Nghiệm thu Dataset v2.1 (Stage 5)

| Chỉ số kiểm định (`data/dataset/qa_stats.json` & `export_hf_dataset.py`) | Kết quả thực tế |
| :--- | :--- |
| Quy mô tổng thể (4 splits) | **6.997 dòng** (`6.243` train · `687` test · `26` real · `41` multihop) / `6.993` `qa_id` duy nhất |
| Độ phủ cấp Điều trên toàn bộ 11 bộ luật | **2.614 / 2.614 Điều (`100,00%`)** |
| Rò rỉ dữ liệu (`train` vs hợp cả 3 tập `test*` trên toàn bộ `evidence_chunk_ids`) | **`0%`** (`0` chunk trùng, `0` Điều trùng) |
| Cấu trúc 3 phần IRAC & Numeric Grounding | **`100,0%`** (`0` gãy dòng tiêu đề, `0` rác `. 1`, `0` `short_answer` rỗng) |
| Câu tự quy chiếu mờ | **`0`** |
| Phân phối văn phong trên `train.jsonl` | **27,45%** human-style (`1.714`) · **12,0%** ViLexNorm noise (`749`) · **285** multi-hop |
| Per-Article Balanced Guard (`train.jsonl`) | **`100,0%`** (`2.354 / 2.354` Điều giữ $\ge 1$ câu sạch chuẩn thuật ngữ luật) |
| Mean Lexical Overlap (`question` vs `raw_text`) | `train`: `69,44%` · `test`: `73,36%` · `test_multihop`: `70,04%` · `test_real_queries`: **`52,55%`** |
| Thẩm định tay 50 mẫu (`spot_check_50_scored.csv`) | **94,0% Pass+Minor** (`41 PASS`, `6 MINOR`, `3 FAIL` → đã vá 4 lỗi hệ thống toàn tập) |
| Kiểm định PyArrow Schema 4 splits `qa` | **PASS 100%** (4 bảng có `schema` trùng khớp tuyệt đối 21 cột) |

---

## 8. Lệnh Tái lập Trọn bộ Stage 5 (`src/curation/`)

```powershell
# Bước 1: Sinh 7 gói câu hỏi trộn lĩnh vực + 50 mẫu chấm tay + Apps Script 1-Link Router
python src/curation/prepare_human_kit.py --split-by mixed --num-packs 7
python src/curation/generate_gforms_script.py

# Bước 2: Triage 67 câu thật (ViLexNorm Dual-View), mở rộng Low-Overlap < 55% & Multi-Hop
python src/curation/upgrade_dataset.py --phase all --workers 2

# Bước 3: Chuyển giọng hàng loạt (Per-Article Balanced Guard) + 12% nhiễu ViLexNorm trên train
python src/curation/humanize_dataset.py --workers 2

# Bước 4: Sinh giao diện HTML chấm tay 50 mẫu & vá 4 lỗi hệ thống phần trả lời
python src/curation/build_spot_check_ui.py
python src/curation/polish_answers.py --workers 2

# Bước 5: Đóng gói chuẩn Hugging Face v2.1 (cục bộ) và xuất bản lên Hub (đọc HF_TOKEN từ .env)
python src/curation/export_hf_dataset.py
python src/curation/export_hf_dataset.py --push
```
