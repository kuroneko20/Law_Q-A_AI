# Chuẩn hóa & Nâng cấp Dataset Theo Ngôn ngữ Con người (Phase 4.6 — Human-Centric Dataset Upgrade)

Tài liệu này mô tả chi tiết phương pháp luận, cơ sở nghiên cứu học thuật, kiến trúc kỹ thuật của [`src/data/upgrade_dataset.py`](../src/data/upgrade_dataset.py) và kết quả nghiệm thu thực tế **Pha 2A** trong quá trình đưa bộ dữ liệu **Vietnam Legal AI** tiến gần nhất tới ngôn ngữ hỏi đáp đời thường của người Việt Nam.

---

## 1. Động lực thực chứng: Khoảng cách giữa Câu hỏi Tổng hợp và Câu hỏi Con người

Sau khi hoàn thành GĐ 4.5 (**6.519 mẫu Q&A**, **100% độ phủ 2.614 Điều**) và GĐ 5 (**Hybrid RRF đạt Chunk Recall@5 = 96,73%**), kiểm định định lượng sâu chỉ ra một vấn đề kinh điển của Legal NLP (**Cross-Register Lexical Mismatch**):
- Trung bình **76,4%** từ khóa trong câu hỏi synthetic (`test.jsonl`) trùng trực tiếp với từ vựng trong `raw_text` gốc, khiến `BM25-only` đạt tới `93,90%` — cao hơn đáng kể so với truy vấn ngoài đời thực (~65–75% trên Zalo Legal).
- 100% câu hỏi ở phiên bản v1.0 là đơn điều luật (`single_hop`), chưa phản ánh tình huống người dân hỏi gộp 2 văn bản (Luật ↔ Nghị định ↔ Bộ luật Hình sự).
- Còn `7/6.519` mẫu (`0,11%`) chứa từ tự quy chiếu mờ (*"tội này"*, *"quy định này"*).

---

## 2. Cơ sở Học thuật về Ngôn ngữ Hỏi Đời thường Tiếng Việt

Quy trình thu thập và thiết kế `upgrade_dataset.py` kế thừa trực tiếp từ 5 nhóm công trình nghiên cứu tiếng Việt & quốc tế đã công bố:

| Công trình / Dataset | Công bố | Đóng góp áp dụng vào Phase 4.6 |
| :--- | :--- | :--- |
| **ViLexNorm** (*Thanh-Nhi Nguyen, Kiet Van Nguyen — UIT*) | **EACL 2024** (`arXiv:2401.16403`) | Phân loại 3 nguồn nhiễu người Việt tự gõ (*typo/nhầm dấu*, *teencode/viết tắt*, *khẩu ngữ*). Áp dụng thiết kế **Dual-View**: lưu nguyên `question_raw` (đo độ bền nhiễu) và `question` (chỉ sửa typo rõ ràng, **bảo toàn 100% khẩu ngữ**). |
| **Which Works Best for Vietnamese? (IR across Domains)** (*Long S. T. Nguyen, Tho T. Quan et al.*) | **ACL Anthology** | Giới thiệu `CSConDa` & `EduCoQA`, chỉ ra sụt giảm truy xuất do *cross-register lexical mismatch* và câu hỏi *underspecified*; xác nhận Hybrid Retrieval (BM25 + Dense) là kiến trúc ổn định nhất. |
| **VlogQA** (*Thinh Ngo, Kiet Nguyen — NLP@UIT*) | **ACL Anthology** | Đặc trưng văn nói tiếng Việt: lược bỏ chủ ngữ, đại từ kể chuyện thân mật (*tui, ông kia, bà kia, chú tôi, bên đó*), tiểu từ tình thái cuối câu (*vậy, nha, sao, bị gì, bị sao không*). |
| **Zalo Legal Retrieval (2021)** & **ALQAC** | Zalo AI / ALQAC | Mô phỏng khoảng cách từ vựng dân dã (*"vay xã hội đen"*, *"độn giá"*, *"dắt bò ra cao tốc"*) với thuật ngữ luật (*"cho vay lãi nặng"*, *"dẫn dắt vật nuôi"*). |
| **LegalBench-RAG** (*Pipitone & Alami*) & **LIMA / AlpaGasus** | `arXiv:2408.10343`, NeurIPS 2023 / ICLR 2024 | Hỗ trợ câu hỏi đa điều luật (`multi_hop`, `evidence_chunk_ids`) và nguyên tắc lọc nghiêm ngặt kết hợp thẩm định của con người. |

---

## 3. Quy trình Thu thập Human-in-the-Loop (Chặng 1)

Để thu được ngôn ngữ hỏi thật **không bị "mớm từ" bởi văn bản luật**:
1. **[`src/data/prepare_human_kit.py`](../src/data/prepare_human_kit.py):** Chọn lọc **84 tình huống thực tế** (64 đơn điều luật + 20 cặp đa điều luật có cosine similarity `BAAI/bge-m3` $\ge 0.68\text{–}0.72$, **cố tình ẩn hoàn toàn `raw_text` hàn lâm**, chỉ hiển thị ý chính đời thường & khung phạt). Tách cứng nhãn `split_origin` (`train_seed` vs `test_benchmark`) ngay từ đầu để bảo đảm **0% Data Leakage**.
2. **Chia 7 gói đa lĩnh vực (`pack_01..07_mixed`):** Mỗi gói đúng 12 tình huống trộn đủ 4 lĩnh vực (9–10 đơn + 2–3 đa điều luật), **không bắt buộc điền hết** để cộng tác viên thoải mái chọn chủ đề gần gũi nhất.
3. **[`src/data/generate_gforms_script.py`](../src/data/generate_gforms_script.py) → Google Apps Script 1-Link Round-Robin Router:** Tự động tạo 7 Google Forms + 1 Google Sheet tổng hợp + 1 đường link Web App duy nhất (`doGet()` dùng `LockService`) tự chia đề xoay vòng đều 7 gói cho mọi cộng tác viên.

---

## 4. Kiến trúc 4 Pha của [`src/data/upgrade_dataset.py`](../src/data/upgrade_dataset.py)

```mermaid
flowchart TD
    IN["google_forms_responses.csv<br/>(67 câu thật từ 6 cộng tác viên)<br/>Lexical Overlap = 49.8%"] --> P2A["Pha 2A: Human Query Triage<br/>(Chuẩn ViLexNorm Dual-View)"]
    P2A -->|"on_topic / partial_topic<br/>+ pass IRAC & Numeric"| VQA["valid_human_qa.jsonl (57 câu)<br/>• test_benchmark (26) -> test_real_queries.jsonl<br/>• train_seed (31) -> train.jsonl + Few-Shot"]
    P2A -->|"off_topic (trật chủ đề)<br/>KHÔNG gán ép chunk_id sai"| STY["style_exemplars_only.jsonl (10 câu)<br/>Chỉ giữ lại để dạy văn phong khẩu ngữ"]
    VQA -->|"Chỉ lấy train_seed (0% leakage)"| P2B["Pha 2B: Few-Shot Low-Overlap Expansion<br/>Áp dụng 6 quy tắc khẩu ngữ VN<br/>Cổng lọc cứng: lexical_overlap < 55%"]
    STY --> P2B
    VQA -->|"Chỉ lấy train_seed"| P2C["Pha 2C: Multi-Hop Cross-Article QA<br/>Ghép cặp cosine >= 0.68 cùng split<br/>Trích dẫn đủ 2 Điều luật"]
    STY --> P2C
    P2B --> P2D["Pha 2D: Dọn 7 câu tự quy chiếu mờ<br/>+ Chuẩn hóa Schema v2.0 (0% leakage)"]
    P2C --> P2D
    VQA --> P2D
```

### Cách xử lý 3 trường hợp thực tế từ dữ liệu con người (Pha 2A)
1. **Sai chính tả, gõ nhầm dấu, ký tự ẩn (`Dual-View` theo ViLexNorm):**
   - Lưu nguyên bản vào `question_raw` (đã loại bỏ ký tự vô hình `\u200b` và khoảng trắng thừa) để đo độ bền thực tế (*Noise Robustness*) ở GĐ 7.
   - Tạo `question` chỉ sửa lỗi gõ phím/nhầm dấu rõ ràng, **cấm tuyệt đối** việc hàn lâm hóa các từ khẩu ngữ như *"tui"*, *"ông kia"*, *"bị gì"*, *"phạt sao"*, *"độn giá"*, *"xã hội đen"*.
2. **Thẩm định độ khớp chủ đề (`on_topic` / `partial_topic` / `off_topic`):**
   - Đối chiếu từng câu hỏi với `raw_text` gốc của `evidence_chunk_ids`. Chỉ câu `on_topic` hoặc `partial_topic` (vẫn trả lời trung thực, không suy diễn ngoài văn bản) mới được sinh đáp án chuẩn IRAC 3 phần + hậu kiểm 100% Numeric Grounding & Citation.
3. **Tận dụng văn phong của câu trật chủ đề (`off_topic`):**
   - Các câu bị lệch sang chủ đề/điều luật khác **tuyệt đối không gán ép vào `chunk_id` sai** (bảo vệ sạch ground-truth Retrieval), nhưng được giữ lại vào kho `style_exemplars_only` làm **Few-Shot Style Exemplars** để dạy Gemini viết tự nhiên như người Việt ở Pha 2B & 2C.

---

## 5. Kết quả Nghiệm thu Thực tế Pha 2A (67 Câu hỏi từ 6 Cộng tác viên)

Nguồn: [`data/human_review/human_queries_triage_report.json`](../data/human_review/human_queries_triage_report.json)

| Chỉ số kiểm định Pha 2A | Kết quả thực tế |
| :--- | :--- |
| Tổng số câu hỏi thu được từ Google Forms | **67 câu** (từ **6 cộng tác viên** độc lập) |
| Phân loại độ khớp chủ đề | `on_topic`: **44** · `partial_topic`: **13** · `off_topic`: **9** · `demoted_to_style_only`: **1** |
| Số câu hợp lệ đưa vào QA (`valid_human_qa.jsonl`) | **57 câu** (`26` `test_benchmark` + `31` `train_seed`, 100% pass IRAC & Numeric Grounding) |
| Số câu giữ riêng để học văn phong (`style_exemplars_only`) | **10 câu** (tránh bẩn `chunk_id`, bảo toàn 100% giá trị khẩu ngữ) |
| **Lexical Overlap trung bình (so với `raw_text`)** | **`52,29%`** *(giảm **24,1 điểm %** so với mức `76,4%` của tập synthetic v1.0)* |
| **Số câu được sửa lỗi chính tả nhẹ (ViLexNorm)** | **3 câu**: `Mecedes → Mercedes`, `đèn nhá → đèn nháy`, `đẩy đủ → đầy đủ` (+ thêm `?`) |

### Một số ví dụ tiêu biểu ghi nhận từ Pha 2A
- **Khớp chuẩn + Lexical Overlap siêu thấp (`25,0%`):** *"Muốn mở phòng khám bệnh thì cần gì?"* → khớp hoàn hảo Khoản 2 Điều 52 Luật Khám bệnh, chữa bệnh 2023.
- **Đa điều luật đời thường (`multi_hop`):** *"Xe gắn máy chở hàng thế nào là không an toàn và bị phạt bao nhiêu?"*, *"Vượt đèn đỏ mà tui khai báo giả thì bị gì?"*, *"Tôi cho bạn mượn ô tô chạy mà họ dính nồng độ cồn thì tôi có bị phạt gì không..."*.
- **Bắt chuẩn `off_topic` để giữ học văn phong:** *"Món này chẳng đáng giá như vậy mà ông kia lại độn giá nó lên, phải xử lý như thế nào theo pháp luật?"* (Điều 266 Luật Thương mại quy định về chứng thư giám định sai, không phải độn giá → chuyển sang `style_exemplars_only`).

---

## 6. Lệnh tái lập (CLI)

```powershell
# Chặng 1: Sinh 7 gói câu hỏi trộn lĩnh vực + 50 mẫu chấm tay + Google Apps Script 1-Link Router
python src/data/prepare_human_kit.py --split-by mixed --num-packs 7
python src/data/generate_gforms_script.py

# Chặng 2 — Pha 2A: Kiểm định câu hỏi con người từ Google Forms (triage + ViLexNorm Dual-View)
python src/data/upgrade_dataset.py --phase triage --batch-size 6 --workers 2

# Chặng 2 — Toàn tập (Pha 2B Low-Overlap < 55% + Pha 2C Multi-Hop + Pha 2D Dọn 7 hạt sạn & Schema v2.0)
python src/data/upgrade_dataset.py --phase all --workers 2
```
