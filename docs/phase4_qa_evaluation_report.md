# Báo cáo Thực hiện & Kiểm định Dữ liệu Q&A (Giai đoạn 4 & 4.5)

Tài liệu này tổng hợp chi tiết những gì đã triển khai trong **Giai đoạn 4 (Sinh dữ liệu Q&A đa phong cách)** và **Giai đoạn 4.5 (Tinh lọc, Làm giàu & Phủ toàn diện Điều luật)**, kèm kết quả kiểm định định lượng (Data QA Audit) trước khi chuyển sang Giai đoạn 5 (Hybrid RAG) và Giai đoạn 6 (RAFT QLoRA Fine-tuning).

---

## 1. Tổng quan công việc đã thực hiện

### 1.1. Giai đoạn 4 — Sinh dữ liệu Q&A đa phong cách (`src/data/generate_qa.py`)
* **Đầu vào:** `data/structured/legal_kb.jsonl` (5.501 bản ghi từ 11 văn bản quy phạm pháp luật).
* **Thiết kế Prompt theo chuẩn học thuật:** Kết hợp **ALQAC** (tách rạch ròi `yes_no` và `free_text`), **LegalBench IRAC / DISC-LawLLM** (câu trả lời 3 phần xuống dòng rõ ràng), **RAFT** (trích dẫn nguyên văn ngắn `"..."` từ `raw_text`, không bịa số liệu) và phân phối câu hỏi thực tế (**MS MARCO / Zalo Legal**).
* **Kiến trúc tối ưu hiệu năng:**
  * Lấy mẫu phân tầng (`Stratified Sampling`): 100% nhóm có chế tài + 500 bản ghi quy định chung = `1.723` chunks.
  * Micro-batching (`--batch-size 4`) + đa luồng (`--workers 2`) + checkpoint/resume tức thì và tự động xoay vòng model dự phòng khi gặp `429 RESOURCE_EXHAUSTED`.
  * **Stratified Group Split 90/10 theo cấp Điều `(so_hieu, dieu_so)`** để đảm bảo 0% data leakage.
* **Kết quả ban đầu sau GĐ 4:** Thu được **4.541 mẫu sạch** (`train`: 4.104, `test`: 437), tỷ lệ vượt hậu kiểm **99.85%**.

### 1.2. Các hạn chế phát hiện qua Audit sau GĐ 4
Quá trình kiểm định độc lập trên 4.541 mẫu sau GĐ 4 chỉ ra 5 điểm cần cải thiện trước khi huấn luyện:
1. **Độ phủ cấp Điều còn thấp (`32.6%` — `852 / 2.614 Điều`):** Nhiều bộ luật quan trọng mới được phủ một phần nhỏ (ví dụ Bộ luật Dân sự 2015 mới phủ `12.0%`, Tố tụng hình sự `18.0%`, Thương mại `16.7%`).
2. **Tên văn bản không dấu:** `1.649` mẫu (`36.3%`) còn chứa chuỗi tên luật không dấu lấy từ tên file gốc (vd: `Bo luat Hinh su 2015`).
3. **Lệch phân bố lĩnh vực & nhãn:** Bộ luật Hình sự 2015 chiếm áp đảo `60.7%` tổng dataset; nhãn `Yes/No` lệch `79.1% "Có"` so với `20.9% "Không"`.
4. **Hạt sạn hình thức câu hỏi:** `204` câu hỏi dài dòng (> 25 từ), `370` câu `yes_no` / `statute_lookup` tự lộ sẵn `"Điều X"`, `3` câu tự quy chiếu (*"theo khoản này"*, *"Điều này"*).
5. **10 mẫu** có con số phạt tiền/án tù chưa khớp 100% với `raw_text`.

### 1.3. Giai đoạn 4.5 — Tinh lọc, Làm giàu & Phủ Điều luật (`src/data/curate_qa.py`)
Áp dụng nguyên lý Data-Centric AI từ **LIMA** *(NeurIPS 2023)*, **AlpaGasus** *(ICLR 2024)* và **DEITA** *(ICLR 2024)* qua 4 pha xử lý:
* **Pha A (Deterministic Cleaning — 0 API):** Chuẩn hóa toàn bộ 11 tên văn bản tiếng Việt có dấu; loại bỏ mẫu tự quy chiếu, trùng lặp và lệch con số (`Numeric Grounding = 100%`).
* **Pha B (Full-Article Gap Filling — Micro-batch 6 Điều/request):** Rà soát toàn bộ `2.614` Điều của 11 bộ luật, chọn chunk đại diện giàu nội dung nhất cho từng Điều còn thiếu và sinh bù 2 câu Q&A ngắn gọn (ưu tiên khai thác ngoại lệ tạo nhãn `"Không"`).
* **Pha C (Authentic Query Rewriting — Micro-batch 10 câu/request):** Viết lại các câu hỏi dài (> 25 từ) hoặc lộ sẵn `"Điều X"` sang phong cách đời thường 6–15 từ, giữ nguyên 100% đáp án đã kiểm định.
* **Pha D (DEITA Diversity Balancing có Coverage Guard + Group Split 90/10):** Giữ 100% câu hỏi phạt tiền, án tù, câu `"Không"` và tối thiểu ≥ 2 câu/Điều; tỉa bớt các câu `"Có"` lặp lại ở những Điều quá nhiều Khoản để cân bằng đa ngành và cân bằng nhãn.

---

## 2. Kết quả đối chiếu Trước vs. Sau Giai đoạn 4.5

| Chỉ số kiểm định (Data QA Audit) | Sau GĐ 4 | **Sau GĐ 4.5 (Chính thức)** | Cải thiện |
| :--- | :---: | :---: | :---: |
| **Tổng số mẫu sạch (`train` / `test`)** | 4.541 (`4.104` / `437`) | **6.344 (`5.703` / `641`)** | **+39.7% quy mô tinh hoa** |
| **Độ phủ cấp Điều (`2.614` Điều / 11 Luật)** | 852 / 2.614 (`32.6%`) | **2.525 / 2.614 (`96.6%`)** | **Tăng gần 3 lần** |
| **Data Leakage (`chunk_id` & cấp `Điều`)** | `0` / `0` | **`0` chunk / `0` Điều trùng** | **Giữ vững 0%** |
| **Numeric Grounding (tiền phạt & án tù)** | 99.1% (`1.148/1.158`) | **100.0% (`1.148/1.148`)** | **Tuyệt đối 100%** |
| **Format xuống dòng 3 phần IRAC** | 100.0% | **100.0% (`6.344/6.344`)** | **Tuyệt đối 100%** |
| **Trích dẫn nguyên văn `"..."` (RAFT)** | 65.0% (`2.953/4.541`) | **78.1% (`4.957/6.344`)** | **+13.1 điểm %** |
| **Tỷ lệ nhãn `Yes/No` (`"Có"` / `"Không"`)** | 79.1% / 20.9% | **62.6% / 37.4%** (`1.687` / `1.008`) | **Cân bằng lý tưởng** |
| **Tỷ trọng Bộ luật Hình sự 2015** | 60.7% *(lệch)* | **27.6%** *(cân bằng đa ngành)* | **Giảm thiên lệch** |
| **Lỗi tên luật không dấu trong `answer`** | 1.649 (`36.3%`) | **1 (`0.0%`)** | **Giảm 99.94%** |
| **Câu hỏi quá dài (> 25 từ)** | 204 (`4.5%`) | **0 (`0.0%`)** | **Loại bỏ 100%** |
| **Câu hỏi lộ sẵn `"Điều X"`** | 370 (`8.1%`) | **3 (`0.0%`)** | **Giảm 99.2%** |
| **Câu hỏi tự quy chiếu / trùng lặp** | 3 / 1 | **0 / 0** | **Loại bỏ 100%** |

---

## 3. Thống kê chi tiết Độ phủ theo 11 Văn bản pháp luật

| Lĩnh vực | Số hiệu văn bản | Tên văn bản | Số Điều đã phủ | Tổng số Điều | Tỷ lệ phủ | Số mẫu Q&A |
| :--- | :--- | :--- | :---: | :---: | :---: | ---: |
| Hình sự & Dân sự | `100/2015/QH13` | Bộ luật Hình sự 2015 | 426 | 426 | **100.0%** | 1.749 |
| Hình sự & Dân sự | `101/2015/QH13` | Bộ luật Tố tụng hình sự 2015 | 510 | 510 | **100.0%** | 1.043 |
| Hình sự & Dân sự | `91/2015/QH13` | Bộ luật Dân sự 2015 | 654 | 689 | **94.9%** | 1.316 |
| Giao thông | `35/2024/QH15` | Luật Đường bộ 2024 | 86 | 86 | **100.0%** | 194 |
| Giao thông | `168/2024/NĐ-CP` | Nghị định 168/2024/NĐ-CP | 52 | 55 | **94.6%** | 326 |
| Giao thông | `36/2024/QH15` | Luật Trật tự, ATGT đường bộ 2024 | 83 | 89 | **93.3%** | 196 |
| Kinh tế | `143/2025/QH15` | Luật Đầu tư 2025 | 51 | 52 | **98.1%** | 125 |
| Kinh tế | `59/2020/QH14` | Luật Doanh nghiệp 2020 | 210 | 218 | **96.3%** | 446 |
| Kinh tế | `36/2005/QH11` | Luật Thương mại 2005 | 302 | 324 | **93.2%** | 611 |
| Y tế | `114/2025/QH15` | Luật Phòng bệnh 2025 | 44 | 44 | **100.0%** | 106 |
| Y tế | `15/2023/QH15` | Luật Khám bệnh, chữa bệnh 2023 | 107 | 121 | **88.4%** | 232 |
| **Tổng cộng** | **11 văn bản** | **4 lĩnh vực pháp lý trọng tâm** | **2.525** | **2.614** | **96.6%** | **6.344** |

*(89 Điều chưa có Q&A chiếm `3.4%`, chủ yếu là các điều khoản chuyển tiếp/bãi bỏ/hiệu lực cuối văn bản đã bị bộ lọc hậu kiểm loại để giữ độ sạch cho tập huấn luyện).*

---

## 4. Phân bổ loại câu hỏi & Phong cách truy vấn

* **Theo `question_type`:** `yes_no`: **2.695** (`42.5%`) · `statute_lookup`: **2.486** (`39.2%`) · `prison_inquiry`: **647** (`10.2%`) · `fine_inquiry`: **516** (`8.1%`).
* **Theo `query_style`:**
  * `short_colloquial` (ngắn gọn, lược bỏ chủ ngữ): **2.976** (`46.9%`, trung vị 14 từ).
  * `casual_scenario` (tình huống đời thường): **2.763** (`43.6%`, trung vị 16 từ).
  * `formal_lookup` (tra cứu chuẩn mực): **605** (`9.5%`, trung vị 19 từ).

### Ví dụ 3 mẫu tiêu biểu trong tập dữ liệu chính thức

1. **`short_colloquial` + `fine_inquiry` (`Bộ luật Hình sự 2015`, Điều 193, Khoản 5):**
   * **Hỏi:** *"Mức phạt tiền bổ sung cho tội bán thực phẩm giả là bao nhiêu?"*
   * **Đáp án ngắn:** `20.000.000 đồng đến 100.000.000 đồng`
   * **Trả lời:** Có đầy đủ 3 phần xuống dòng, trích dẫn chuẩn `Điều 193, Khoản 5, Bộ luật Hình sự 2015 (100/2015/QH13)` và trích dẫn nguyên văn `"cấm đảm nhiệm chức vụ, cấm hành nghề hoặc làm công việc nhất định..."`.

2. **`casual_scenario` + `prison_inquiry` (`Bộ luật Hình sự 2015`, Điều 310, Khoản 3):**
   * **Hỏi:** *"Vi phạm quy định về vật liệu hạt nhân gây thiệt hại tài sản 2 tỷ đồng thì bị phạt bao nhiêu năm tù?"*
   * **Đáp án ngắn:** `15 năm đến 20 năm tù`
   * **Trả lời:** Khớp chính xác khung hình phạt và điểm d khoản 3 Điều 310.

3. **`yes_no` nhãn `"Không"` (`Nghị định 168/2024/NĐ-CP`, Điều 20, Khoản 1):**
   * **Hỏi:** *"Tài xế hướng dẫn khách ngồi đúng vị trí có bị phạt không?"*
   * **Đáp án ngắn:** `Không`
   * **Trả lời:** Giải thích rõ quy định chỉ xử phạt hành vi `"không hướng dẫn hành khách đứng, nằm, ngồi đúng vị trí..."`.

---

## 5. Kết luận nghiệm thu
Bộ dữ liệu `data/dataset/train.jsonl` (**5.703 mẫu**) và `data/dataset/test.jsonl` (**641 mẫu**) cùng báo cáo `data/dataset/qa_stats.json` đã **đạt toàn bộ tiêu chí nghiệm thu** về độ sạch, độ phủ điều luật (`96.6%`), độ chính xác con số (`100.0%`), cân bằng nhãn và chống rò rỉ dữ liệu (`0%`), sẵn sàng chuyển sang **Giai đoạn 5 (Hybrid Search: FAISS `BAAI/bge-m3` + BM25 + RRF)**.
