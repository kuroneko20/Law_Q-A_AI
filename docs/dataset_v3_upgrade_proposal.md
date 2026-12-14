# Dự thảo Đề xuất Nâng cấp Dữ liệu & Chất lượng Đồ án — Roadmap `Dataset v3.0`

> **Mục đích tài liệu:** Dự thảo kỹ thuật & phân tích phương án nâng cấp toàn diện **Pipeline I (Data Engineering)** hướng tới phiên bản **`Dataset v3.0`** cho đồ án **Vietnam Legal AI (Hybrid RAG + RAFT QLoRA)**, xuất phát trực tiếp từ **5 ý tưởng nâng cấp của tác giả** kết hợp với **bằng chứng định lượng thực đo từ Stage 8 (`n = 810` mẫu)**.

---

## 1. Xuất phát điểm: Các Điểm yếu Thực đo từ Stage 8 Cần Giải quyết

Kết quả đánh giá đối chứng **Base `Qwen2.5-7B-Instruct` vs `RAFT QLoRA`** trên 810 mẫu (`docs/stage8_evaluation_report.md`) đã chứng minh mô hình mạnh vượt trội ở `IRAC` (`100%`), `Zero Year-Glitch` (`0/810`), `True Abstention` (`100%` vs `50%`), `Yes/No Macro-F1` (`89,47%`, `+10,01%`) và `Numeric Factuality` (`85,61%`, `+15,16%`). Tuy nhiên, 3 nút thắt dữ liệu thực sự đã lộ diện rất rõ:

| Nút thắt phát hiện ở Stage 8 | Bằng chứng thực đo | Liên hệ trực tiếp tới 5 Option nâng cấp |
| :--- | :--- | :--- |
| **1. Over-Refusal cao trên câu hỏi đời thường ngắn/ít trùng từ** | `False Refusal = 40,00%` (`8/20` ca `full_hit`) trên `test_real` (so với `5,31%` trên `test`). | **Option 1** (kiểm định giọng người thật cho tập train) + **Option 3** (tình huống diễn đàn) + **Option 4** (câu hỏi khái quát *"bị gì / bị sao?"*). |
| **2. Câu hỏi khái quát bị gò bó vào 1 Khoản đơn lẻ** | Nhiều ca `numeric_mismatch` trên `test` do câu hỏi không chỉ định Khoản (*"tội X đi tù mấy năm?"*) trong khi Gold chỉ lấy 1 Khoản đơn lẻ thay vì tổng hợp đủ chế tài toàn Điều. | **Option 4** (`broad_sanction_inquiry` — tổng hợp đầy đủ phạt tiền, phạt tù, hình phạt bổ sung toàn Điều). |
| **3. Tập `test_real` & tình huống phức tạp còn nhỏ; phạm vi mới 11 bộ luật** | `test_real` mới có `26` câu; các lĩnh vực dân sinh rất "nóng" (Lao động, Đất đai, Hôn nhân, Thuế, BHXH) mới chỉ nằm ở tập Abstention. | **Option 3** (thu thập & gán nhãn tình huống thực tế) + **Option 5** (mở rộng có chọn lọc các bộ luật dân sinh). |

---

## 2. Phân tích Chi tiết 5 Option Nâng cấp

### Option 1: Xây dựng Bộ Kiểm định "Giọng Con Người" (`Human-Likeness Verifier` — Decision Tree kết hợp Agent)

#### 2.1. Bài toán thực tế
Ở Stage 5, các câu hỏi được sinh/paraphrase theo hướng dẫn 6 đặc trưng khẩu ngữ, nhưng mới dừng ở lọc rule đơn giản (`lexical_overlap < 55%`). Thực tế vẫn còn tình trạng một số câu do LLM sinh ra mang "mùi AI" (*"Xin hỏi theo quy định hiện hành thì hành vi X sẽ phải chịu trách nhiệm pháp lý như thế nào?"*), trong khi câu người thật hỏi thường rất ngắn, bỏ chủ ngữ, hỏi trực diện hậu quả (*"giết người bị gì?"*, *"quên mang bằng lái bị phạt sao?"*).

#### 2.2. So sánh 2 cách tiếp cận & Đề xuất Kiến trúc Lai (2 Tầng)

| Tiêu chí | Chỉ dùng **Decision Tree** (ML truyền thống) | Chỉ dùng **LLM-Agent Judge** | **Đề xuất: Kiến trúc Lai 2 Tầng (Decision Tree + Critic Agent)** |
| :--- | :--- | :--- | :--- |
| **Khả năng giải thích (Explainability)** | **Rất cao** (vẽ được cây quyết định trực quan đưa vào báo cáo đồ án). | Trung bình (hộp đen, phụ thuộc prompt). | **Tối ưu:** Có cây quyết định giải thích quy luật + lý do sửa chi tiết từ Agent. |
| **Chi phí & Tốc độ** | `0 đồng`, chạy 7.000 câu trong `< 1 giây` trên CPU. | Tốn API & thời gian nếu chấm toàn bộ 7.000 câu. | **Rẻ hơn ~70%:** Cây quyết định lọc ngay vùng chắc chắn (`PASS`/`FAIL`), chỉ gửi vùng xám cho Agent. |
| **Độ chính xác ngữ nghĩa** | Yếu khi bắt sự tự nhiên tinh tế về ngữ dụng/văn phong. | Rất mạnh về cảm thụ tự nhiên tiếng Việt. | **Kết hợp cả hai điểm mạnh.** |

#### 2.3. Thiết kế Bộ Đặc trưng (Features) cho Decision Tree (`scikit-learn` / `max_depth = 4..5`)
Dữ liệu huấn luyện cho cây quyết định lấy từ **chính dữ liệu đối chứng có sẵn + mở rộng**:
- **Nhãn `1` (Human-like):** `67` câu thật từ 6 cộng tác viên (Stage 5) + `~150–200` câu hỏi thật ẩn danh từ diễn đàn (Option 3).
- **Nhãn `0` (AI/Formal-like):** `~250` câu synthetic chuẩn hàn lâm từ Stage 4 (`query_style == formal_lookup` / `overlap > 70%`).

**8 đặc trưng định lượng dễ giải thích (đưa vào báo cáo cực kỳ thuyết phục):**
1. `lexical_overlap_to_law`: Tỷ lệ từ trùng khớp với `raw_text` điều luật (người thật thường `< 0.50`, AI thường `> 0.65`).
2. `word_count`: Độ dài câu (người thật thường `7–22` từ; AI hay dài `25–45` từ).
3. `has_bureaucratic_phrase`: Có chứa cụm từ hành chính/khuôn mẫu AI không (*"theo quy định của pháp luật"*, *"hành vi vi phạm"*, *"trách nhiệm pháp lý"*, *"được quy định như thế nào"*).
4. `has_statute_number`: Có nhắc thẳng số Điều/Khoản/Số hiệu luật không (người dân thường không thuộc số Điều).
5. `colloquial_pronoun_score`: Tần suất đại từ/khẩu ngữ đời thường (*"tôi"*, *"em"*, *"mình"*, *"chú tôi"*, *"ông kia"*, *"bị sao"*, *"bị gì"*, *"có bị ... không"*).
6. `question_intent_directness`: Hỏi thẳng hậu quả/hành động (*"phạt bao nhiêu"*, *"đi tù không"*, *"được không"*) thay vì hỏi định nghĩa học thuật.
7. `semantic_sim_to_human_centroid`: Cosine similarity (dùng sẵn `BAAI/bge-m3`) giữa câu hỏi và tâm cụm câu người thật (`human_centroid`) trừ đi khoảng cách tới tâm cụm câu AI (`ai_centroid`).
8. `sentence_complexity`: Số mệnh đề / dấu phẩy trong câu (câu AI hay lồng 2–3 mệnh đề phụ).

#### 2.4. Luồng Generator ↔ Verifier (Vòng lặp tự sửa tối đa 2 vòng)

```mermaid
flowchart LR
    Q["Câu hỏi ứng viên (LLM sinh)"] --> DT["Tầng 1: Decision Tree Verifier<br/>(8 features định lượng, CPU <1ms)"]
    DT -- "p_human >= 0.75" --> PASS["PASS: Đạt chuẩn giọng người"]
    DT -- "p_human <= 0.35" --> REWRITE["Tầng 2: Critic Agent<br/>Chỉ rõ lỗi 'mùi AI' & viết lại"]
    DT -- "0.35 < p_human < 0.75<br/>(Vùng xám)" --> JUDGE["Tầng 2: LLM Judge Agent<br/>Chấm điểm tự nhiên 1-5 + Lý do"]
    JUDGE -- "Score >= 4" --> PASS
    JUDGE -- "Score <= 3" --> REWRITE
    REWRITE -- "Tối đa 2 vòng" --> DT
```

> **Giá trị học thuật cho đồ án:** Đây là một đóng góp phương pháp luận rất rõ nét (*Explainable Human-Likeness Verification Pipeline*). Bạn có thể đưa hình **cây quyết định (feature importance + confusion matrix)** và bảng so sánh **tỷ lệ chấp nhận của người thật (Human Evaluation)** trước & sau khi lọc qua Verifier trực tiếp vào báo cáo/slide bảo vệ!

---

### Option 2: So sánh & Định vị Khác biệt so với Các Dataset Hiện có trên Mạng

Để hội đồng thấy rõ **tại sao không dùng lại bộ dữ liệu cũ mà phải xây bộ riêng**, đồ án nên có **1 chương/mục riêng** (và bảng so sánh thực nghiệm) đối chiếu trực diện với các benchmark phổ biến:

| Tiêu chí so sánh | **Zalo Legal Retrieval (2021)** | **ALQAC (2021–2024)** | **Các bộ QA crawl web / diễn đàn (TVPL, LawNet...)** | **Dự án của bạn (`v2.1 → v3.0`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Tính cập nhật pháp luật** | Luật đến 2020–2021 (nhiều luật đã hết hiệu lực, vd NĐ 100/2019). | Cập nhật từng năm nhưng giới hạn 1 số bộ luật thi đấu. | **Rủi ro cao về Temporal Drift** (nhiều bài trả lời cũ 2018–2022 sai mức phạt hiện hành). | **Cập nhật 2024–2025** (NĐ `168/2024`, Luật TTATGTĐB `2024`, Luật Đầu tư `2025`, Luật Phòng bệnh `2025`). |
| **Tác vụ hỗ trợ** | Chỉ **Retrieval** (không có câu trả lời). | Retrieval + Yes/No + câu trả lời ngắn (ít giải thích IRAC). | Chỉ Q&A dạng văn bản tự do (thiếu cấu trúc, khó kiểm chứng số liệu). | **End-to-End RAG + RAFT:** Retrieval + IRAC 3 phần + Structured Penalty Metadata + Numeric Grounding. |
| **Câu hỏi đa điều luật (Multi-Hop)** | Rất ít / không gán nhãn tường minh. | Hạn chế. | Không tách bạch `evidence_chunk_ids`. | **Có nhãn `multi_hop` & `evidence_chunk_ids` rõ ràng** (liên kết chéo Luật ↔ Nghị định xử phạt). |
| **Câu hỏi khái quát & Tình huống đời thực** | Chủ yếu câu hỏi ngắn, thiếu câu tình huống phức hợp. | Văn phong bán-chuẩn hóa. | Tự nhiên nhưng **chứa nhiều nhiễu, thiếu đối chiếu Điều/Khoản mới**. | **Tình huống thực tế + Broad Sanction Inquiry (Option 3 & 4)** có kiểm chứng bằng **Human-Likeness Verifier (Option 1)**. |
| **Khả năng từ chối (Abstention)** | Không có. | Không có. | Không có (model học từ web rất dễ bịa luật). | **Có tập Abstention ngoài phạm vi chuyên biệt** (`100%` True Abstention ở Stage 8). |

**Điểm khác biệt cốt lõi (USP) cần nhấn mạnh để tạo lợi thế vượt trội cho `v3.0`:**
1. **Không làm "bản sao" của dữ liệu crawl web:** Giữ câu hỏi tự nhiên như diễn đàn nhưng **100% câu trả lời đều được tổng hợp & neo số liệu mới nhất trực tiếp từ văn bản gốc 2024–2025**, loại bỏ hoàn toàn lỗi luật cũ (*Temporal Staleness*).
2. **Định lượng được độ tự nhiên (`Human-Likeness Score`)** thay vì chỉ nói cảm tính.
3. **Thử nghiệm Zero-shot Cross-Benchmark (rất ăn điểm khi bảo vệ đồ án!):** Lấy 1 lát cắt ~100–200 câu từ **Zalo Legal / ALQAC công khai** (lọc các câu thuộc 11 bộ luật còn hiệu lực) làm **External Out-of-Distribution (OOD) Test Set** để đo khả năng tổng quát hóa của Retriever & RAFT QLoRA ngoài tập dữ liệu tự tạo!

---

### Option 3: Mở rộng Xử lý Tình huống Thực tế & Thu thập Dữ liệu từ Diễn đàn có Gán nhãn

#### 3.1. Phân loại 2 dạng câu hỏi thực tế cần bổ sung
1. **Tình huống đa tình tiết (Case-Based / Scenario Reasoning):**
   - Ví dụ: *"Anh A đi xe máy có nồng độ cồn 0,3 mg/lít khí thở, lại vượt đèn đỏ và không mang theo GPLX thì tổng cộng bị xử lý những gì?"*
   - Hoặc: *"Ông B mượn xe ô tô của tôi rồi tự ý mang đi cầm cố lấy 200 triệu bỏ trốn, đây là tội lừa đảo hay lạm dụng tín nhiệm, bị phạt sao?"*
   - Giúp mô hình học cách **bóc tách tình tiết → đối chiếu từng điều kiện định tội/định khung → tổng hợp chế tài** thay vì chỉ tra 1 câu 1 đáp án.
2. **Câu hỏi thực tế thu thập từ diễn đàn / cộng đồng công khai:**
   - Nguồn tham khảo hợp lệ cho nghiên cứu học thuật (chỉ lấy câu hỏi công khai, tuân thủ đạo đức nghiên cứu): các diễn đàn thảo luận tiếng Việt, chuyên mục hỏi-đáp pháp luật công khai, hoặc mở rộng thêm đợt Google Forms tình huống thực tế từ sinh viên/người đi làm.

#### 3.2. Quy trình 5 bước Thu thập & Gán nhãn An toàn (Tránh 3 cạm bẫy lớn!)

| Cạm bẫy khi lấy dữ liệu diễn đàn | Cách xử lý bắt buộc trong Pipeline v3.0 |
| :--- | :--- |
| **1. Rò rỉ thông tin cá nhân (PII)** *(tên thật, SĐT, biển số xe, địa chỉ, tên công ty)* | **Bước 1 — PII Scrubbing:** Dùng regex + bước lọc chuẩn hóa thay toàn bộ tên thật thành `"ông A / công ty X"`, xóa SĐT/CCCD/biển số trước khi lưu. |
| **2. Câu trả lời trên diễn đàn sai luật hoặc dùng luật cũ** | **Bước 2 — Chỉ lấy CÂU HỎI, bỏ câu trả lời diễn đàn:** Tuyệt đối không train theo câu trả lời của cư dân mạng; câu trả lời chuẩn phải được sinh mới từ `legal_kb.jsonl` (2024–2025) và qua kiểm định. |
| **3. Lẫn lộn câu ngoài phạm vi 11 bộ luật** | **Bước 3 — Scope Routing (Phân luồng tự động + người duyệt):** Câu thuộc 11 bộ luật → gán nhãn `evidence_chunk_ids` & đưa vào tập `scenario` / `test_real_v3`; câu ngoài 11 bộ luật (Đất đai, Lao động, Hôn nhân...) → đưa thẳng vào kho **`real_abstention`** siêu thực tế! |

**Mục tiêu quy mô khả thi (không tốn quá nhiều công sức gán nhãn tay):**
- Thu thập & lọc sạch **~300–500 câu hỏi tình huống thực tế** (trong đó ~`200–300` câu in-scope để bổ sung vào `train` và nâng `test_real` từ `26` lên **`100` câu**; ~`100` câu out-of-scope để làm bộ `test_abstention_real` đáng tin cậy hơn 30 câu hiện tại).
- **Lợi ích trực tiếp cho Stage 8:** Tăng mạnh mật độ câu hỏi đời thường/tình huống có Oracle trong tập train + hạ tỷ lệ Abstention từ `16%` xuống `8–10%` sẽ **trị dứt điểm lỗi `Over-Refusal 40%` trên `test_real`**!

---

### Option 4: Mở rộng Câu hỏi Khái quát & Tổng hợp Đầy đủ Chế tài (`Broad Sanction Inquiry`)

> **Đánh giá:** Đây là **ý tưởng có ROI cao nhất và sát thực tế người dùng nhất** trong cả 5 option!

#### 4.1. Vấn đề hiện tại
Hiện nay, dữ liệu chia theo từng `Khoản` (ví dụ `Điều 123 Khoản 1`, `Điều 123 Khoản 2`), nên câu hỏi và câu trả lời bị trói chặt vào 1 loại chế tài hẹp:
- Người dùng thực tế hỏi: **"Giết người bị gì?"**, **"Lừa đảo bị xử sao?"**, **"Đánh nhau gây thương tích bị phạt gì?"**, **"Vượt đèn đỏ bị xử lý thế nào?"**.
- Với câu hỏi này, trả lời *"đi tù từ 12 đến 20 năm"* theo mỗi Khoản 1 là **thiếu nghiêm trọng** (thiếu khung cơ bản Khoản 2 `7–15 năm`, thiếu chuẩn bị phạm tội Khoản 3 `1–5 năm`, thiếu hình phạt bổ sung Khoản 4 `cấm hành nghề 1–5 năm, quản chế` — hoặc với giao thông là thiếu **trừ điểm GPLX / tước GPLX** bên cạnh tiền phạt!).

#### 4.2. Giải pháp Thiết kế: Tạo Lớp Dữ liệu Mới `broad_sanction_inquiry` (Cấp Toàn Điều — Article-Level Aggregation)

1. **Tự động gom nhóm từ `legal_kb.jsonl` (0 công crawl mới!):**
   - Nhóm toàn bộ các chunk thuộc cùng một `(so_hieu, dieu_so)` có ít nhất 1 chunk chứa chế tài (`fine_range`, `prison_range`, `additional_penalty`).
   - Kiểm tra nhanh trong 11 bộ luật hiện có: ta có hàng trăm Điều chế tài (Bộ luật Hình sự ~314 Điều phần Các tội phạm + Nghị định `168/2024/NĐ-CP` ~48 Điều xử phạt giao thông!).
2. **Sinh đa dạng cách hỏi khái quát đời thường (không nhắc mức phạt cụ thể hay số Khoản):**
   - Ví dụ mẫu:
     - *"Giết người bị gì?"* / *"Tội giết người bị xử lý như thế nào?"*
     - *"Vượt đèn đỏ ô tô bị phạt những gì?"* / *"Lái ô tô vượt đèn đỏ bị xử sao?"*
     - *"Bán hàng giả thì bị xử phạt ra sao?"*
3. **Chuẩn hóa Cấu trúc Câu trả lời IRAC cho `broad_sanction_inquiry` (Đủ mọi loại chế tài):**
   ```markdown
   **Kết luận:** Người phạm tội giết người có thể bị xử phạt các mức hình phạt chính gồm **phạt tù từ 01 năm đến 20 năm, tù chung thân hoặc tử hình** (tùy khung tình tiết), kèm **hình phạt bổ sung** như cấm hành nghề/công việc nhất định từ 01 đến 05 năm, phạt quản chế hoặc cấm cư trú từ 01 đến 05 năm.
   **Căn cứ pháp lý:** Điều 123 (Khoản 1, Khoản 2, Khoản 3 và Khoản 4), Bộ luật Hình sự 2015 (100/2015/QH13).
   **Giải thích:**
   - *Khung tăng nặng (Khoản 1):* Phạt tù từ 12 đến 20 năm, tù chung thân hoặc tử hình (nếu có tình tiết định khung như giết từ 02 người trở lên, giết người dưới 16 tuổi, có tính chất côn đồ...).
   - *Khung cơ bản (Khoản 2):* Phạt tù từ 07 đến 15 năm (không thuộc trường hợp Khoản 1).
   - *Chuẩn bị phạm tội (Khoản 3):* Phạt tù từ 01 đến 05 năm.
   - *Hình phạt bổ sung (Khoản 4):* Cấm hành nghề, quản chế hoặc cấm cư trú từ 01 đến 05 năm.
   *(Nếu bạn có tình tiết cụ thể như hậu quả, đối tượng hoặc hành vi chuẩn bị, hãy cung cấp thêm để xác định chính xác khung áp dụng.)*
   ```
4. **Hỗ trợ đồng bộ ở tầng Retrieval (`src/retrieval/`):**
   - Bổ sung tính năng **Sibling-Clause Expansion (Mở rộng Khoản cùng Điều)** nhẹ: khi câu hỏi thuộc dạng hỏi khái quát chế tài (`"bị gì"`, `"bị sao"`, `"xử lý thế nào"`) và Top-1 trúng `Điều X`, Retriever tự động kéo gom thêm các Khoản còn lại của `Điều X` (trong ngân sách token `<= 2.500` ký tự) để LLM có **đủ toàn bộ các khung hình phạt** trước khi trả lời!
   - Đây là cải tiến cực kỳ thông minh, ít tốn chi phí và tạo hiệu ứng **WOW rõ rệt** khi demo trực tiếp trên `app.py` trước hội đồng!

---

### Option 5 (Optional): Mở rộng Phạm vi Corpus Pháp luật (11 → 14–16 Văn bản Dân sinh)

> **Nguyên tắc triển khai:** **Chỉ thực hiện SAU KHI Option 1 → 4 đã hoàn thiện và được kiểm chứng trên 11 bộ luật hiện có**, vì thêm văn bản luật sẽ đòi hỏi chạy lại một phần Pipeline I (`crawl → chunk → extract_schema → QA`) và re-encode `bge-m3` + re-train LoRA.

Nếu các Option 1–4 đã ổn định và bạn còn thời gian/ngân sách, thứ tự ưu tiên mở rộng đề xuất theo **mức độ thiết thực với người dân + độ gọn kích thước văn bản**:

| Thứ tự ưu tiên | Văn bản đề xuất bổ sung | Lý do ưu tiên | Quy mô ước tính |
| :-: | :--- | :--- | :---: |
| **1 (Ưu tiên cao nhất)** | **Bộ luật Lao động 2019** (`45/2019/QH14`) | Lĩnh vực được hỏi nhiều bậc nhất (thử việc, OT, nghỉ phép, sa thải, lương), câu hỏi rất đời thường. | ~220 Điều (~550 chunks) |
| **2 (Ưu tiên cao)** | **Luật Hôn nhân và Gia đình 2014** (`52/2014/QH13`) | Văn bản gọn, câu hỏi tình huống rất phong phú (ly hôn, tài sản chung/riêng, nuôi con, cấp dưỡng). | ~133 Điều (~300 chunks) |
| **3 (Gọn, mới 2023)** | **Luật Căn cước 2023** (`26/2023/QH15`) & **Luật Cư trú 2020** (`68/2020/QH14`) | Rất ngắn (~46 + 38 Điều), cập nhật mới, hay hỏi về tạm trú / cấp đổi thẻ căn cước. | ~84 Điều (~200 chunks) |
| **4 (Lớn, cân nhắc kỹ)** | **Luật Đất đai 2024** (`31/2024/QH15`) hoặc **Luật BHXH 2024** (`41/2024/QH15`) | Rất mới & có giá trị thực tiễn cao, nhưng văn bản rất dài (~260 / ~141 Điều) — tốn nhiều quota Gemini & thời gian train hơn. | ~140–260 Điều |

*(Lưu ý khoa học: Ngay cả khi mở rộng thêm 3–4 bộ luật trên, vẫn cần giữ lại ít nhất 2–3 lĩnh vực **không đưa vào corpus** như Luật Thuế, Luật Sở hữu trí tuệ, Luật Nghĩa vụ quân sự để duy trì tập `test_abstention` đo khả năng từ chối ngoài phạm vi!)*

---

## 3. Ma trận Đánh giá ROI & Lộ trình Thực thi Đề xuất (`Dataset v3.0`)

| Option | Giá trị học thuật / Điểm đồ án | Tác động thực tế lên Demo & Metrics | Chi phí (API / Colab CU / Công sức) | Độ ưu tiên |
| :--- | :---: | :---: | :---: | :-: |
| **Option 4 — Câu hỏi khái quát & Tổng hợp chế tài (`broad_sanction_inquiry` + Sibling Expansion)** | Rất cao | **Cực cao** (giải quyết ngay câu hỏi *"giết người bị gì?"*, giảm Over-Refusal, tăng trải nghiệm `app.py`) | Thấp (tận dụng 100% `legal_kb.jsonl` sẵn có) | **P0 — Làm trước** |
| **Option 1 — Hybrid Human-Likeness Verifier (Decision Tree + Critic Agent)** | **Xuất sắc** (đóng góp phương pháp luận có biểu đồ cây quyết định) | Cao (chuẩn hóa chất lượng giọng người trên toàn bộ tập train v3.0) | Thấp – Trung bình (Decision Tree chạy CPU 0đ, Agent chỉ chạy vùng xám) | **P0 — Làm song song/kế tiếp** |
| **Option 2 — So sánh & External OOD Benchmark (Zalo/ALQAC)** | **Rất cao** (tạo tính thuyết phục tuyệt đối trước hội đồng) | Trung bình (thêm tập đánh giá độc lập khách quan) | Rất thấp (chủ yếu phân tích + 1 lượt eval nhỏ) | **P1** |
| **Option 3 — Tình huống phức tạp & Dữ liệu diễn đàn có gán nhãn** | Cao | **Rất cao** (nâng `test_real` lên ~100 câu, trị dứt điểm `Over-Refusal 40%`) | Trung bình (cần bước lọc PII + kiểm duyệt tay ~100–200 câu) | **P1** |
| **Option 5 — Mở rộng thêm 2–4 bộ luật dân sinh** | Trung bình – Cao (tăng quy mô ứng dụng) | Cao cho Demo cuối, nhưng tăng chi phí re-index & re-train | Cao (crawl + schema + QA + re-encode + re-train) | **P2 (Optional)** |

> **Trạng thái:** Bản dự thảo ý tưởng ban đầu đã được chốt và chuyển thành **Kế hoạch Thực thi Chính thức (chia 2 phần Baseline Gốc `v2.1` vs Baseline Update `v3.0` theo trình tự chuẩn hóa)** tại [`v3_research_plan_and_baseline.md`](./v3_research_plan_and_baseline.md).

### Lộ trình 4 Bước Chuẩn hóa (xem chi tiết tại [`v3_research_plan_and_baseline.md`](./v3_research_plan_and_baseline.md))

1. **Bước 1–2 (Chặng 2A — ĐÃ HOÀN THÀNH):** Thu thập & lọc PII/NFC/Anti-SEO `740` câu công khai từ HF Hub (`phamson02/tuvanphapluat`, Zalo Legal, ALQAC) → **Re-fit Decision Tree Verifier bản cân bằng `v3.0` (`n=501`, 5-Fold CV `Acc = 86,23%`, `Prec = 82,67%`, `AUC = 0,889`)**.
2. **Bước 3 (Chặng 2B — KẾ TIẾP):** Sinh `broad_sanction_inquiry` (`432` Điều chế tài) + gán nhãn & tái sinh đáp án IRAC 2024–2025 cho tình huống công khai In-Scope + lập `test_abstention_v3` (~100 câu) và `test_ood_external` (~100–150 câu) — tất cả đi qua Decision Tree `v3.0` bản chuẩn.
3. **Bước 4 (Chặng 3):** Hợp nhất `Dataset v3.0` (`0%` leakage), đóng gói RAFT `10%` Abstention, Re-train QLoRA (`group_by_length=True`) & chạy **Ablation Study 3 chiều (`Base` vs `v2.1` vs `v3.0`)**.
4. **Bước 5 (Chặng 4 — Optional):** Mở rộng luật dân sinh (*Bộ luật Lao động 2019*, *Luật Hôn nhân & Gia đình 2014*) sau khi Bước 4 đạt mục tiêu định lượng.

---

## 4. Các Điểm Cần Chốt Trước Khi Bắt Tay Triển Khai

Trước khi viết code cho bất kỳ chặng nào trong lộ trình `v3.0`, bạn hãy rà soát và chốt giúp 4 câu hỏi ngắn sau:
1. **Thứ tự ưu tiên:** Bạn đồng ý bắt đầu từ **Chặng 1 (Option 4: `broad_sanction_inquiry` + Option 1: Decision Tree & Critic Agent Verifier)** trước không?
2. **Nguồn dữ liệu diễn đàn (Option 3):** Bạn dự định tự chuẩn bị danh sách câu hỏi thô (từ diễn đàn/nhóm cộng đồng hoặc mở thêm 1 đợt Google Forms), hay muốn tôi thiết kế sẵn **script thu thập/làm sạch từ nguồn mở công khai** (ví dụ các tập câu hỏi mở trên Hugging Face / diễn đàn công khai không vi phạm ToS)?
3. **Ngân sách train lại (Colab Pro):** Bạn có sẵn sàng chạy lại **1 lượt fine-tune `Qwen2.5-7B` bản v3.0** trên Colab Pro L4 (khi bật `group_by_length=True` sẽ nhanh hơn bản v2.1 khá nhiều) sau khi hoàn thiện dataset v3.0 không?
4. **Mục tiêu đồ án:** Bạn đang nhắm tới **đồ án tốt nghiệp / báo cáo nghiên cứu (cần nhiều biểu đồ, ablation study v2.1 vs v3.0, cây quyết định, OOD benchmark)** hay thiên về **sản phẩm demo thực tế (ưu tiên mở rộng luật dân sinh Option 5)**?
