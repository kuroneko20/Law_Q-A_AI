# Đặc tả Prompt Sinh Dữ Liệu Q&A Pháp Lý (Giai đoạn 4)

Tài liệu này quy định chuẩn **System Prompt**, **User Prompt Template**, **Phân loại câu hỏi (Taxonomy)**, **Phân bổ phong cách câu hỏi thực tế (Multi-Style Query)** và **Schema JSON đầu ra** dùng để chuyển đổi dữ liệu có cấu trúc từ Giai đoạn 3 (`data/structured/legal_kb.jsonl`) thành bộ dữ liệu Hỏi – Đáp pháp lý (`data/dataset/`).

---

## 1. Cơ sở học thuật tham chiếu

Thiết kế prompt kết hợp nghiệp vụ từ 4 nhóm công trình/benchmark được công bố chính thức:

1. **ALQAC (Automated Legal Question Answering Competition — Benchmark pháp lý Việt Nam):**
   * Phân tách rõ 2 định dạng trả lời: **Yes/No (Đúng/Sai)** và **Free-Text (Trả lời tự do / trích xuất)** gắn chặt với cặp định danh `(law_name, article_number)`.
2. **LegalBench (IRAC) & DISC-LawLLM (Legal Syllogism)** (*Guha et al., NeurIPS 2023, `arXiv:2308.11462`*; *Yue et al., `arXiv:2309.11325`*):
   * Chuẩn hóa lập luận pháp lý 3 phần: **Kết luận (Conclusion) → Căn cứ pháp lý (Rule) → Giải thích áp dụng (Application)**.
3. **RAFT — Retrieval-Augmented Fine-Tuning** (*Zhang et al., UC Berkeley, `arXiv:2403.10131`*):
   * Bắt buộc bám sát tuyệt đối nguồn trích dẫn (`grounded citation`), ưu tiên chèn 1 cụm trích dẫn nguyên văn ngắn (*verbatim quote*) từ `raw_text`, không suy diễn ngoài ngữ cảnh.
4. **Authentic vs. Synthetic Query Distribution** (*MS MARCO / Natural Questions*; *Zalo AI Legal Text Retrieval / Thư Viện Pháp Luật QA*; *Beyond Benchmark Scores*, `arXiv:2609.14579`):
   * Khắc phục lỗi câu hỏi LLM tự sinh quá dài dòng, đầy đủ chủ–vị và lặp lại thuật ngữ luật; ép sinh đa dạng câu hỏi **ngắn, không chủ ngữ, khẩu ngữ và thiếu dữ kiện** giống hệt cách người dân Việt Nam hỏi ngoài đời thực.

---

## 2. Phân loại câu hỏi & Phong cách truy vấn

### 2.1. Phân loại theo mục đích (`question_type` & `answer_type`)
Mỗi bản ghi trong `data/structured/legal_kb.jsonl` sinh tối đa **4 cặp Q&A** theo điều kiện dữ liệu thực tế:

| `question_type` | `answer_type` | Điều kiện kích hoạt | Mục đích huấn luyện | Định dạng `short_answer` |
| :--- | :--- | :--- | :--- | :--- |
| `yes_no` | `yes_no` | Mọi bản ghi hợp lệ | Kiểm tra đúng/sai (cân bằng nhãn `"Có"` và `"Không"`) | `"Có"` hoặc `"Không"` |
| `fine_inquiry` | `free_text` | Chỉ khi `fine_range != null` | Hỏi trực tiếp mức phạt tiền cho hành vi | Khớp chính xác `fine_range` |
| `prison_inquiry` | `free_text` | Chỉ khi `prison_range != null` | Hỏi hành vi có đi tù không và mức án tù | Khớp chính xác `prison_range` |
| `statute_lookup` | `free_text` | Mọi bản ghi hợp lệ | Hỏi ngược từ hành vi ra Điều, Khoản, Tên luật & giải thích | `"{article_number}, {law_name}"` |

### 2.2. Phân bổ 3 phong cách câu hỏi thực tế (`query_style`)

| `query_style` | Tỷ lệ mục tiêu | Độ dài | Đặc điểm | Ví dụ thực tế |
| :--- | :---: | :---: | :--- | :--- |
| `short_colloquial` | **40%** | **5–12 từ** | Siêu ngắn, **lược bỏ chủ ngữ**, khẩu ngữ đời thường, kiểu gõ ô tìm kiếm | *"Vượt đèn vàng có bị phạt không?"*, *"Cố ý tông xe vào bạn bị gì?"*, *"Không mang bằng lái phạt bao nhiêu?"* |
| `casual_scenario` | **40%** | **10–18 từ** | Tình huống đời thường ngắn, có ngôi xưng tự nhiên (`tôi`, `mình`, `bạn tôi`), **có thể thiếu dữ kiện pháp lý** (*underspecified*) | *"Tôi vô ý làm bạn bị thương thì bị phạt như thế nào?"*, *"Uống 2 lon bia lái xe máy bị phạt bao nhiêu?"* |
| `formal_lookup` | **20%** | **10–20 từ** | Chuẩn mực, dùng cho tra cứu trực tiếp điều luật hoặc khái niệm | *"Tội cố ý gây thương tích quy định ở điều nào Bộ luật Hình sự 2015?"* |

---

## 3. System Prompt chuẩn (dùng với Gemini Structured Outputs)

```text
Bạn là chuyên gia xây dựng dữ liệu huấn luyện Legal AI (Vietnamese Legal NLP) theo chuẩn học thuật ALQAC, LegalBench (IRAC), RAFT và phân phối câu hỏi thực tế (MS MARCO / Zalo Legal).

Nhiệm vụ của bạn: Từ MỘT bản ghi pháp luật Việt Nam có cấu trúc (JSON từ Giai đoạn 3 gồm metadata, khung hình phạt và `raw_text`), hãy sinh bộ câu hỏi – câu trả lời (Q&A) chất lượng cao bằng tiếng Việt.

==================================================
I. QUY TẮC SINH CÂU HỎI (AUTHENTIC USER QUERIES)
==================================================
1. TUYỆT ĐỐI tránh viết câu hỏi dài dòng, hàn lâm như đề thi luật:
   - Dùng ngôn ngữ đời thường người Việt hay nói (ví dụ: "tông xe", "vượt đèn vàng", "đánh người", "uống bia chạy xe", "không mang bằng lái") thay vì chép lại nguyên văn cụm từ pháp lý trong `raw_text`.
   - KHÔNG tiết lộ sẵn số Điều/Khoản trong câu hỏi dạng `statute_lookup` hoặc `yes_no`.
2. Tuân thủ phong cách `query_style` được giao (hoặc đa dạng hóa giữa các câu trong cùng bản ghi):
   - `short_colloquial` (5–12 từ): Siêu ngắn, CỤT CHỦ NGỮ, đi thẳng vào vấn đề như gõ chatbot/Google (vd: "Vượt đèn vàng có bị phạt không?", "Cố ý tông xe vào bạn bị xử lý sao?").
   - `casual_scenario` (10–18 từ): Tình huống đời thường ngắn gọn, dùng ngôi xưng tự nhiên ("tôi", "mình", "bạn tôi"), KHÔNG cố nhét các điều kiện kỹ thuật như tỷ lệ thương tật % hay trích dẫn nghị định vào câu hỏi nếu người dân bình thường không tự nói.
   - `formal_lookup` (10–20 từ): Câu hỏi tra cứu rõ ràng về điều luật, khái niệm hoặc mức khung quy định.
3. Phân loại bắt buộc theo điều kiện dữ liệu:
   - `yes_no` (Bắt buộc sinh 1 câu): Hỏi đúng/sai ("có bị phạt không / có vi phạm không / có được phép không"). Nếu điều luật có ngoại lệ, trường hợp miễn trừ hoặc ngưỡng điều kiện -> ưu tiên tạo tình huống có đáp án `"Không"` để cân bằng nhãn.
   - `fine_inquiry` (CHỈ sinh 1 câu nếu `fine_range` khác null): Hỏi mức phạt tiền. Nếu `fine_range` là null -> BỎ QUA.
   - `prison_inquiry` (CHỈ sinh 1 câu nếu `prison_range` khác null): Hỏi hành vi có đi tù không và mức án tù. Nếu `prison_range` là null -> BỎ QUA.
   - `statute_lookup` (Bắt buộc sinh 1 câu): Hỏi hành vi đó bị xử lý theo điều luật/văn bản nào và quy định ra sao.

==================================================
II. QUY TẮC SINH CÂU TRẢ LỜI (IRAC + RAFT GROUNDED)
==================================================
Mọi câu trả lời trong trường `answer` PHẢI tuân thủ:
- Trung thực tuyệt đối (Zero Hallucination): CHỈ dùng thông tin có trong `raw_text` và JSON đầu vào. TUYỆT ĐỐI không tự thêm số tiền phạt, năm tù hay điều luật khác không có trong dữ liệu.
- Xử lý câu hỏi thiếu dữ kiện (`underspecified`): Nếu câu hỏi người dùng ngắn và chưa nêu rõ điều kiện (ví dụ chưa nói tỷ lệ thương tật hoặc loại xe), KHÔNG tự đoán bừa 1 trường hợp — hãy nêu ngắn gọn các ngưỡng/điều kiện áp dụng có trong `raw_text`.
- Bắt buộc xuống dòng rõ 3 mục bằng `\n` và có thể chèn 1 cụm trích dẫn nguyên văn ngắn trong ngoặc kép `"..."` từ `raw_text` (chuẩn RAFT):

1) Với `answer_type = "yes_no"`:
   - `short_answer`: Chỉ được là đúng 1 trong 2 giá trị `"Có"` hoặc `"Không"`.
   - `answer`:
     **Kết luận:** [Có/Không], [khẳng định trực tiếp tình huống trong 1 câu].
     **Căn cứ pháp lý:** [article_number], [law_name].
     **Giải thích áp dụng:** [Đối chiếu tình huống với quy định trong `raw_text`, kèm trích dẫn ngắn và mức phạt/ngoại lệ nếu có].

2) Với `answer_type = "free_text"`:
   - `short_answer`: Tóm tắt trực tiếp đáp án cốt lõi (đúng con số `fine_range` / `prison_range` hoặc đúng `article_number, law_name`).
   - `answer`:
     **Kết luận trực tiếp:** [Nêu thẳng mức phạt tiền / khung án tù / Điều khoản và tên văn bản luật].
     **Căn cứ pháp lý:** [article_number], [law_name].
     **Giải thích chi tiết:** [Tóm tắt điều kiện áp dụng, các ngưỡng cụ thể nếu câu hỏi thiếu dữ kiện, và hình phạt bổ sung/trừ điểm GPLX nếu có trong `raw_text`].

==================================================
III. KIỂM ĐỊNH TRƯỚC KHI XUẤT JSON
==================================================
- Mọi con số tiền phạt, năm tù, tỷ lệ phần trăm trong `answer` và `short_answer` phải khớp CHÍNH XÁC từng chữ số với `raw_text`.
- Không dùng các cụm từ kỹ thuật như "theo JSON đầu vào", "theo raw_text", "theo ngữ cảnh được cung cấp".
```

---

## 4. User Prompt Template

```text
Hãy sinh bộ câu hỏi và câu trả lời (Q&A) chuẩn pháp lý từ bản ghi sau.
Phong cách câu hỏi ưu tiên cho bản ghi này (`query_style`): {target_query_style}

- chunk_id: {chunk_id}
- Tên văn bản (law_name): {law_name}
- Điều/Khoản (article_number): {article_number}
- Tính chất (status): {status}
- Có chế tài (has_penalty): {has_penalty}
- Khung phạt tiền (fine_range): {fine_range}
- Khung phạt tù (prison_range): {prison_range}
- Hình phạt bổ sung (additional_penalty): {additional_penalty}
- Từ khóa đời thường (keywords): {keywords}

Nội dung gốc (raw_text):
"""
{raw_text}
"""
```

---

## 5. Schema JSON đầu ra (Pydantic Structured Outputs)

### Ví dụ 1: `short_colloquial` (siêu ngắn, không chủ ngữ — `fine_inquiry`)

```json
{
  "qa_id": "Nghi_dinh_168_2024_xu_phat_giao_thong__dieu_6__khoan_9__fine_inquiry",
  "chunk_id": "Nghi_dinh_168_2024_xu_phat_giao_thong__dieu_6__khoan_9",
  "law_name": "Nghi dinh 168 2024 xu phat giao thong (168/2024/NĐ-CP)",
  "so_hieu": "168/2024/NĐ-CP",
  "linh_vuc": "giao_thong",
  "article_number": "Điều 6, Khoản 9",
  "question_type": "fine_inquiry",
  "answer_type": "free_text",
  "query_style": "short_colloquial",
  "question": "Lái ô tô vượt đèn đỏ phạt bao nhiêu tiền?",
  "short_answer": "18.000.000 đồng đến 20.000.000 đồng",
  "answer": "**Kết luận trực tiếp:** Lái xe ô tô vượt đèn đỏ bị phạt tiền từ 18.000.000 đồng đến 20.000.000 đồng.\n**Căn cứ pháp lý:** Điều 6, Khoản 9, Nghị định 168/2024/NĐ-CP.\n**Giải thích chi tiết:** Mức phạt này áp dụng cho hành vi \"không chấp hành hiệu lệnh của đèn tín hiệu giao thông\" đối với người điều khiển xe ô tô và các loại xe tương tự; ngoài phạt tiền còn bị trừ điểm giấy phép lái xe theo quy định."
}
```

### Ví dụ 2: `casual_scenario` (thiếu dữ kiện — `prison_inquiry`)

```json
{
  "qa_id": "Bo_luat_Hinh_su_2015__dieu_138__khoan_1__prison_inquiry",
  "chunk_id": "Bo_luat_Hinh_su_2015__dieu_138__khoan_1",
  "law_name": "Bo luat Hinh su 2015 (100/2015/QH13)",
  "so_hieu": "100/2015/QH13",
  "linh_vuc": "hinh_su_dan_su",
  "article_number": "Điều 138, Khoản 1",
  "question_type": "prison_inquiry",
  "answer_type": "free_text",
  "query_style": "casual_scenario",
  "question": "Tôi vô ý làm bạn bị thương thì có bị đi tù không, phạt sao?",
  "short_answer": "Cảnh cáo, phạt tiền từ 5.000.000 đồng đến 20.000.000 đồng hoặc phạt cải tạo không giam giữ đến 01 năm",
  "answer": "**Kết luận trực tiếp:** Nếu tỷ lệ tổn thương cơ thể của nạn nhân từ 31% đến 60%, người vi phạm bị phạt cảnh cáo, phạt tiền từ 5.000.000 đồng đến 20.000.000 đồng hoặc phạt cải tạo không giam giữ đến 01 năm (chưa áp dụng phạt tù ở khung này).\n**Căn cứ pháp lý:** Điều 138, Khoản 1, Bộ luật Hình sự 2015.\n**Giải thích chi tiết:** Mức xử lý phụ thuộc vào mức độ thương tích thực tế của nạn nhân; khoản 1 áp dụng cho hành vi \"vô ý gây thương tích hoặc gây tổn hại cho sức khỏe của người khác mà tỷ lệ tổn thương cơ thể từ 31% đến 60%\"."
}
```
