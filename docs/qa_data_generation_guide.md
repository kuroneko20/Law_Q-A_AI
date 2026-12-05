# Quy trình Tạo & Kiểm định Dữ liệu Q&A Pháp lý (Giai đoạn 4)

Tài liệu này mô tả chi tiết quy trình kỹ thuật (Data Engineering Workflow) để biến `data/structured/legal_kb.jsonl` (**5.501 bản ghi** từ Giai đoạn 3) thành bộ dữ liệu huấn luyện & đánh giá sạch (`train.jsonl`, `test.jsonl`, và `test_real_queries.jsonl`) sẵn sàng cho Hybrid RAG và RAFT QLoRA Fine-tuning.

> Đặc tả chi tiết System Prompt, Multi-Style Query và Schema JSON xem tại [`docs/qa_prompt_spec.md`](./qa_prompt_spec.md).

---

## 1. Luồng xử lý tổng thể (Pipeline Flow)

```mermaid
flowchart TD
    A["data/structured/legal_kb.jsonl<br/>(5.501 bản ghi từ Phase 3)"] --> B["Bước 1: Lọc & Lấy mẫu Phân tầng<br/>(Stratified Sampling + Gán query_style 40/40/20)"]
    B --> C["Bước 2: Sinh Q&A bằng Gemini API<br/>(Structured Outputs + Micro-Batch + Checkpoint)"]
    C --> D["data/dataset/all_qa_raw.jsonl"]
    D --> E["Bước 3: Hậu kiểm Tự động (Data QA)<br/>(Kiểm số phạt, Citation, Format 3 dòng, Độ dài câu hỏi)"]
    E --> F["Bước 4: Stratified Group Split 90/10 theo chunk_id<br/>(Chống Data Leakage tuyệt đối)"]
    F --> G1["data/dataset/train.jsonl (90%)<br/>-> Bước 5: Đóng gói RAFT (85-90% Oracle+Distractors, 10-15% Abstention)"]
    F --> G2["data/dataset/test.jsonl (10%)<br/>+ test_real_queries.jsonl (30-50 câu hỏi thật do người tự gõ)"]
```

---

## 2. Chi tiết 5 bước tạo dữ liệu Q&A

### Bước 1: Lọc, Lấy mẫu Phân tầng & Gán `query_style`
Trong 5.501 bản ghi hiện có ở `legal_kb.jsonl`: **670** chunk có án tù, **536** chunk có tiền phạt, **4.277** chunk không có chế tài (78%).
* **Loại bỏ (Filter out):** Các chunk quá ngắn hoặc chỉ là điều khoản thi hành/hiệu lực thuần túy (*"có hiệu lực thi hành từ ngày..."*, *"chịu trách nhiệm thi hành..."*).
* **Stratified Sampling (tránh loãng tập train):**
  * Lấy **100%** nhóm có chế tài (`has_penalty = true` ≈ 1.100–1.200 chunks).
  * Lấy mẫu phân tầng theo lĩnh vực **~400–600 chunks** đại diện từ nhóm `has_penalty = false` (ưu tiên quyền/nghĩa vụ, nguyên tắc, hợp đồng, khám chữa bệnh, đầu tư...).
  * Tổng mục tiêu đầu vào: **~1.500–1.800 chunks** → sinh ra khoảng **2.500–3.500 cặp Q&A** chất lượng cao (điểm ngọt cho QLoRA 7B trên Colab T4).
* **Gán phân bổ phong cách câu hỏi (`query_style`) theo chuẩn MS MARCO / Zalo Legal:**
  * **40% `short_colloquial`** (5–12 từ, siêu ngắn, không chủ ngữ, khẩu ngữ).
  * **40% `casual_scenario`** (10–18 từ, tình huống đời thường ngắn, có thể thiếu dữ kiện *underspecified*).
  * **20% `formal_lookup`** (10–20 từ, chuẩn mực / tra cứu điều luật kiểu ALQAC).

---

### Bước 2: Sinh Q&A an toàn & tiết kiệm Quota API
Tái sử dụng kiến trúc vận hành đã kiểm chứng ở `src/data/extract_schema.py`:
1. **Ép định dạng bằng Pydantic (`QABatchResponse`):** Đảm bảo đủ trường `question_type`, `answer_type`, `query_style`, `question`, `short_answer`, `answer`.
2. **Micro-batching (`--batch-size 3`):** Output sinh Q&A dài hơn Phase 3 (~3–4 cặp/chunk), nên gom 3 chunk/request để giữ ổn định chất lượng và tiết kiệm gấp 3 lần quota RPD (kèm fallback gọi lẻ nếu batch sót chunk).
3. **Checkpoint / Resume theo `chunk_id`:** Ghi nối từng dòng (`flush()`) vào `data/dataset/all_qa_raw.jsonl`, chạy lại tự động bỏ qua `chunk_id` đã xử lý.
4. **Model & Cooldown:** Dùng `gemini-3.1-flash-lite` + fallback tự động (`gemini-3.5-flash` → `gemini-flash-lite-latest`) khi dính `429 RESOURCE_EXHAUSTED`.
5. **Temperature:** Đặt `temperature = 0.3` để câu hỏi đa dạng, tự nhiên hơn nhưng câu trả lời vẫn bám sát văn bản gốc.

---

### Bước 3: Hậu kiểm chất lượng tự động (Automated Data QA)
Chạy bộ lọc kiểm định tự động trước khi chia tập:
1. **Chuẩn hóa & kiểm tra `yes_no`:** `answer_type == "yes_no"` bắt buộc có `short_answer in {"Có", "Không"}`. Thống kê tỷ lệ `"Có"`/`"Không"` — cảnh báo nếu `"Có"` > 70% để bổ sung câu ngoại lệ mang nhãn `"Không"`.
2. **Kiểm tra điều kiện chế tài:** Loại bỏ `fine_inquiry` nếu `fine_range is None`, loại `prison_inquiry` nếu `prison_range is None`.
3. **Kiểm tra Citation Grounding & Format 3 mục:** `answer` phải chứa đúng số Điều (`Điều {dieu_so}`) của chunk gốc và có đủ 3 nhãn mục (`Kết luận`, `Căn cứ pháp lý`, `Giải thích`) phân tách bằng dấu xuống dòng `\n`.
4. **Kiểm tra độ dài câu hỏi (Anti-Verbose):** Thống kê độ dài trung bình của nhóm `short_colloquial` (mục tiêu ≤ 14 từ); gắn cờ nếu câu hỏi dài bất thường (> 35 từ) hoặc lặp nguyên văn câu luật.
5. **Chống rò rỉ prompt & khử trùng lặp:** Loại mẫu chứa cụm `"raw_text"`, `"JSON đầu vào"`, `"theo ngữ cảnh được cung cấp"` và loại câu hỏi trùng lặp trong cùng `chunk_id`.

---

### Bước 4: Chia tập Train / Test & Tạo bộ Golden Real-Query Test
1. **Stratified Group Split 90/10 theo `chunk_id`** (hoặc `(so_hieu, dieu_so)`):
   * Đảm bảo **0% rò rỉ điều luật** giữa `train.jsonl` (90%) và `test.jsonl` (10%).
   * Bảo toàn tỷ lệ các lĩnh vực (`giao_thong`, `hinh_su_dan_su`, `kinh_te`, `y_te`), loại câu hỏi (`yes_no` / `free_text`) và phong cách (`query_style`).
2. **Tạo bộ Golden Real-Query Test (`data/dataset/test_real_queries.jsonl`):**
   * Tự biên soạn thêm **30–50 câu hỏi thật siêu ngắn / không chủ ngữ / khẩu ngữ** (ví dụ: *"vượt đèn vàng phạt không"*, *"cố ý tông bạn bị gì"*, *"vô ý làm thương bạn phạt sao"*) để đánh giá thực lực ngoài đời thực ở Phase 7, tránh bị điểm ảo trên tập synthetic (`arXiv:2609.14579`).

---

### Bước 5: Đóng gói dữ liệu theo chuẩn RAFT (Sau Phase 5, trước Phase 6)
Sau khi xây xong Hybrid Search (`FAISS + BM25 + RRF`) ở Giai đoạn 5, đóng gói `train.jsonl` → `data/dataset/train_raft.jsonl` theo đúng paper **RAFT** (*Zhang et al., `arXiv:2403.10131`*):
* **$P = 85\text{–}90\%$ mẫu (Oracle + 4 Hard-Negative Distractors):** Ghép 1 chunk đáp án đúng trộn ngẫu nhiên vị trí với 4 chunk nhiễu liên quan nhất lấy từ `retriever.py`.
* **$(1 - P) = 10\text{–}15\%$ mẫu (Distractors Only — Abstention):** Cố tình loại chunk đúng khỏi Top-5, chỉ giữ 5 chunk nhiễu và gán đáp án mẫu từ chối (*"Hiện tại cơ sở dữ liệu pháp luật được cung cấp chưa có thông tin đầy đủ để kết luận chính xác câu hỏi này..."*) để chống model bịa số tiền phạt hoặc năm tù.

---

## 3. Tiêu chí nghiệm thu dữ liệu Q&A (Checklist trước khi sang Phase 5)

| Tiêu chí | Ngưỡng đạt yêu cầu |
| :--- | :--- |
| Tỷ lệ mẫu pass hậu kiểm tự động (Schema + Citation + Format 3 dòng) | **≥ 98%** |
| Tỷ lệ rò rỉ `chunk_id` giữa `train.jsonl` và `test.jsonl` | **0%** (Tuyệt đối không trùng) |
| Tỷ lệ phân bổ `query_style` (`short_colloquial` / `casual_scenario` / `formal_lookup`) | Gần **40% / 40% / 20%** |
| Độ dài trung bình câu hỏi nhóm `short_colloquial` | **5–12 từ** (ngắn gọn, tự nhiên) |
| Tỷ lệ nhãn `"Có"` / `"Không"` trong nhóm `yes_no` | Không lệch quá **70% / 30%** |
| Kiểm tra thủ công ngẫu nhiên 30 mẫu (Human Spot-Check) | **≥ 95%** khớp đúng số tiền phạt, án tù và điều luật gốc |
| Quy mô tập đánh giá | **≥ 200 câu** (`test.jsonl`) + **30–50 câu** (`test_real_queries.jsonl`) |
