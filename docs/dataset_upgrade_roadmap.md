# Lộ trình Nâng cấp Chất lượng Dataset Pháp lý Việt Nam (Phase 4.6 — Human-in-the-Loop, Low-Overlap & Multi-Hop)

Tài liệu này mô tả lộ trình kỹ thuật và cơ sở học thuật nhằm khắc phục triệt để các giới hạn thực tế được phát hiện qua kiểm định độc lập sau Giai đoạn 4.5 và Giai đoạn 5, trước khi công bố chính thức bộ dữ liệu lên **Hugging Face Hub** và tiến vào **Giai đoạn 6 (RAFT QLoRA Fine-tuning)**.

---

## 1. Chẩn đoán Thực chứng các Giới hạn Hiện tại (Baseline v1.0)

Qua kiểm định trực tiếp trên bộ dữ liệu hiện có (`6.519` mẫu Q&A: `5.847` train / `672` test; `5.501` chunks từ `11` văn bản luật; `100%` độ phủ `2.614/2.614` Điều) và kết quả Giai đoạn 5 (`Hybrid RRF Chunk Recall@5 = 96,73%`), 4 giới hạn học thuật cần khắc phục đã được định lượng rõ:

| Hạng mục kiểm định | Thực trạng v1.0 (Hiện tại) | Tác động thực tế / Hạn chế | Mục tiêu nâng cấp (v2.0) |
| :--- | :--- | :--- | :--- |
| **1. Lexical Overlap (`test Q` vs `raw_text`)** | **76,4%** *(100% synthetic)* | Câu hỏi tổng hợp chia sẻ quá nhiều từ khóa với văn bản luật → `BM25-only R@5 = 93,90%` cao hơn thực tế ngoài đời (~65–75% trên Zalo Legal). | Bổ sung **Human Real Queries** + tập mở rộng **Low-Overlap (`< 55%`)** học phong cách trực tiếp từ câu hỏi tác giả viết. |
| **2. Độ phức tạp suy luận (`hop_type`)** | **100% Single-Hop** (`0%` Multi-Hop) | Mọi câu hỏi chỉ gắn đúng 1 chunk; chưa bao phủ tình huống thực tế cần nối chéo 2–3 điều luật (Luật ↔ Nghị định, Hành chính ↔ Hình sự). | Bổ sung **300–500 mẫu Multi-Hop** có `evidence_chunk_ids` gồm 2–3 chunks liên kết thực sự. |
| **3. Thẩm định con người (Human Gold)** | **0 mẫu** được chấm tay | Chưa có chỉ số *Human Agreement Rate* độc lập để khẳng định độ đúng lập luận pháp lý (ngoài kiểm định rule-based). | **Human Spot-Check 50 mẫu** phân tầng từ `test.jsonl` (mục tiêu **≥ 95%**) + **30 câu hỏi ngoài phạm vi** (`Abstention`). |
| **4. Hạt sạn tự quy chiếu mờ** | **7 / 6.519 mẫu (`0,11%`)** | Còn vài câu chứa cụm mơ hồ như *"tội này"*, *"quy định này"* (vô nghĩa khi đứng độc lập ngoài ngữ cảnh). | Loại bỏ / viết lại sạch **100%** (`0 / N` câu tự quy chiếu mờ). |

---

## 2. Cơ sở Học thuật Tham chiếu

1. **Authentic vs. Synthetic Query Distribution** (*MS MARCO, Zalo Legal Retrieval, `arXiv:2609.14579`*): Tác giả trực tiếp đặt câu hỏi khi **chỉ đọc tóm tắt đời thường (ẩn `raw_text` hàn lâm)** nhằm tạo phân phối câu hỏi tự nhiên, sau đó dùng làm *Few-Shot Style Exemplars* để giảm độ trùng từ vựng.
2. **Multi-Hop & Multi-Evidence Legal Retrieval** (*LegalBench-RAG `arXiv:2408.10343`*; *ALQAC Multi-Article QA*): Hỗ trợ truy xuất và đánh giá `Recall@5` khi câu trả lời đòi hỏi đồng thời nhiều điều khoản (`evidence_chunk_ids`).
3. **Data-Centric Curation & Human Verification** (*LIMA, NeurIPS 2023*; *AlpaGasus, ICLR 2024*): Kết hợp lọc tự động chặt chẽ với kiểm định mẫu nhỏ của con người để đạt chuẩn công bố khoa học.

---

## 3. Kiến trúc Luồng Nâng cấp (3 Chặng)

```mermaid
flowchart TD
    A["Dữ liệu v1.0 hiện tại<br/>legal_kb.jsonl (5.501) + train/test (6.519)<br/>+ HybridRetriever (GĐ 5)"] --> B["CHẶNG 1 (CPU Local — 0 API)<br/>src/data/prepare_human_kit.py"]
    B --> B1["data/human_review/reading_guide_for_queries.md<br/>+ my_real_queries_template.csv<br/>(40 chủ đề đơn + 20 cặp đa điều luật, ẩn raw_text)"]
    B --> B2["data/human_review/spot_check_50.csv<br/>(50 mẫu test phân tầng kèm raw_text để chấm tay)"]
    B --> B3["data/human_review/abstention_template.csv<br/>(Khung 30 câu ngoài phạm vi 11 bộ luật)"]

    B1 --> H["TÁC GIẢ THỰC HIỆN (Human-in-the-Loop)<br/>1. Tự gõ 30–50 câu hỏi đời thường<br/>2. Chấm tay 50 mẫu spot-check<br/>3. Duyệt 20–30 câu ngoài phạm vi"]
    B2 --> H
    B3 --> H

    H --> C["CHẶNG 2 (CPU + Gemini API trong .env)<br/>src/data/upgrade_dataset.py"]
    C --> C1["Pha 2A: Tách sạch Human Queries<br/>-> test_real_queries.jsonl (từ Điều tập test)<br/>-> few_shot_seeds (từ Điều tập train, 0% leakage)"]
    C --> C2["Pha 2B: Few-Shot Low-Overlap Expansion<br/>Sinh/viết lại câu hỏi mới (ràng buộc overlap < 55%)"]
    C --> C3["Pha 2C: Multi-Hop Cross-Article QA<br/>Sinh 300–500 câu nối 2–3 điều luật<br/>(Luật<->Nghị định, Hành chính<->Hình sự, Nội bộ)"]
    C --> C4["Pha 2D: Dọn 7 câu tự quy chiếu mờ<br/>+ Hậu kiểm Numeric/IRAC + Group Split 0% leakage"]

    C1 --> D["CHẶNG 3 (CPU Local + Colab Pro nếu cần)<br/>Kiểm định lại GĐ 5 & Xuất bản Hugging Face v2.0"]
    C2 --> D
    C3 --> D
    C4 --> D
    D --> D1["Đo lại Retrieval Recall@5 trên:<br/>1. test.jsonl (in-distribution)<br/>2. test_real_queries.jsonl (human low-overlap)<br/>3. test_multihop.jsonl (đa điều luật)"]
    D --> D2["Xuất bản Hugging Face Hub (cc-by-nc-4.0)<br/>kèm Human Accuracy % & bảng benchmark 3 tầng"]
```

---

## 4. Chi tiết từng Chặng Triển khai

### Chặng 1: Chuẩn bị Gói Dữ liệu Đọc & Chấm tay cho Tác giả (`src/data/prepare_human_kit.py`)
* **Hạ tầng:** 100% **CPU máy cá nhân** (0 tốn API, 0 tốn Colab Compute Units).
* **Nguyên tắc chống rò rỉ (Zero Leakage Design):**
  * Các chủ đề được gắn sẵn nhãn nguồn `split_origin`: `train_seed` (lấy từ các Điều thuộc `train.jsonl` — sẽ dùng làm *few-shot exemplars* cho Gemini) và `test_benchmark` (lấy từ các Điều thuộc `test.jsonl` — **chỉ dùng làm `test_real_queries.jsonl`**, tuyệt đối không đưa vào prompt sinh tập train).
* **3 sản phẩm xuất tại `data/human_review/` (mã hóa `utf-8-sig` mở đẹp bằng Excel & VS Code):**
  1. `reading_guide_for_queries.md` + `my_real_queries_template.csv`:
     * **40 chủ đề đơn điều luật** (phân đều 4 lĩnh vực `giao_thong`, `hinh_su_dan_su`, `kinh_te`, `y_te`), chỉ hiển thị `action_summary` + `fine_range` / `prison_range` + tên văn bản (**ẩn `raw_text` hàn lâm** để câu hỏi bạn gõ không bị dính từ vựng luật).
     * **20 cặp chủ đề đa điều luật** do `HybridRetriever` (GĐ 5) tự động đề xuất dựa trên độ tương đồng ngữ nghĩa cao giữa 2 Điều/2 văn bản khác nhau (vd: Luật TTATGTĐB `36/2024/QH15` ↔ Nghị định `168/2024/NĐ-CP`; Nghị định `168/2024/NĐ-CP` ↔ BLHS `100/2015/QH13`; BLDS `91/2015/QH13` ↔ Luật Thương mại `36/2005/QH11`).
  2. `spot_check_50.csv`: **50 mẫu phân tầng ngẫu nhiên** từ `test.jsonl` kèm `raw_text` gốc bên cạnh để tác giả chấm `human_verdict` (`PASS` / `FAIL`) và `error_note`.
  3. `abstention_template.csv`: Khung **30 câu hỏi ngoài phạm vi 11 văn bản** (Luật Lao động, Luật Đất đai 2024, Luật Hôn nhân & Gia đình, Luật Thuế TNCN, Luật Cư trú, Bảo hiểm xã hội) phục vụ đo `Abstention Rate` ở GĐ 7.

### Chặng 2: Mở rộng Low-Overlap, Sinh Multi-Hop & Dọn sạch Hạt sạn (`src/data/upgrade_dataset.py`)
* **Hạ tầng:** CPU máy cá nhân + **Gemini API** cấu hình sẵn trong `.env` (micro-batching + checkpoint/resume).
* **4 Pha xử lý:**
  1. **Pha 2A — Nhập & Kiểm định dữ liệu tác giả viết:**
     * Chuyển các câu nhóm `test_benchmark` → `data/dataset/test_real_queries.jsonl` (đáp án chuẩn IRAC được sinh từ đúng `evidence_chunk_ids` tương ứng và hậu kiểm 100% Numeric Grounding + tác giả duyệt lại nhanh).
     * Trích các câu nhóm `train_seed` làm **bộ Few-Shot Style Exemplars** (ngôn ngữ thật của người dùng Việt Nam).
     * Tổng hợp điểm từ `spot_check_50.csv` → xuất báo cáo `human_spot_check_stats.json` (tỷ lệ `Human Accuracy %`).
  2. **Pha 2B — Few-Shot Low-Overlap Expansion:**
     * Đưa các câu hỏi thật của tác giả vào System Prompt để Gemini viết lại / sinh bổ sung câu hỏi đời thường (không chép cụm từ trong `raw_text`) cho các Điều trọng tâm trong `train` và `test`.
     * **Bộ lọc hậu kiểm mới:** Tính trực tiếp `lexical_overlap(question, raw_text)` và chỉ chấp nhận các mẫu mở rộng đạt **`lexical_overlap < 0.55`** (giảm mạnh so với mức `0.764` hiện tại).
  3. **Pha 2C — Sinh Bộ câu hỏi Đa điều luật (Multi-Hop Cross-Article QA):**
     * Sử dụng `HybridRetriever` (`faiss.index`) khai thác 3 nhóm cặp liên kết có căn cứ thực tế:
       - **Nhóm 1 (Luật ↔ Nghị định xử phạt):** Hành vi cấm/quy tắc trong Luật TTATGTĐB 2024 (`36/2024/QH15`) + Mức phạt & trừ điểm GPLX trong NĐ `168/2024/NĐ-CP`.
       - **Nhóm 2 (Hành chính ↔ Hình sự):** Vi phạm hành chính trong NĐ `168/2024/NĐ-CP` + Khung án tù trong BLHS 2015 (`100/2015/QH13`) khi có tình tiết gây hậu quả nghiêm trọng.
       - **Nhóm 3 (Điều ↔ Điều nội bộ / liên ngành):** Hai Điều liên kết chặt trong BLDS 2015, Luật Doanh nghiệp 2020, Luật Thương mại 2005, Luật Khám bệnh chữa bệnh 2023.
     * Sinh **300–500 mẫu Multi-Hop** (chia 90/10 theo cụm Điều vào `train.jsonl` và `test_multihop.jsonl`, đảm bảo **0% leakage**), bắt buộc phần `**Căn cứ pháp lý:**` trích dẫn đủ **cả 2 Điều luật** và mọi con số khớp 100% với tập `raw_text` hợp nhất.
  4. **Pha 2D — Dọn sạch 7 câu tự quy chiếu mờ:**
     * Mở rộng `SELF_REF_QUESTION_RE` chặn thêm `\b(tội này|hành vi này|trường hợp này|mức phạt này|quy định này|vụ án này|đối tượng này)\b` và viết lại/loại bỏ dứt điểm 7 mẫu lỗi.

### Chặng 3: Tái Kiểm định GĐ 5 & Xuất bản Hugging Face Hub v2.0
* Chạy lại `retriever.py --eval-test` tách bạch trên **3 tập đánh giá độc lập**:
  1. `test.jsonl` (672+ mẫu in-distribution synthetic)
  2. `test_real_queries.jsonl` (30–50 câu hỏi thật do tác giả tự gõ — đo thực lực chống lệch phân phối từ vựng)
  3. `test_multihop.jsonl` (câu hỏi đa điều luật — đo `Full-Evidence Recall@5` và `Partial Recall@5`)
* Cập nhật `src/data/export_hf_dataset.py` hỗ trợ schema tương thích ngược và xuất bản lên Hugging Face Hub kèm đầy đủ:
  * **Human Accuracy %** (từ 50 mẫu chấm tay)
  * **Lexical Overlap statistics** (trước vs sau nâng cấp)
  * **Bảng Benchmark Retrieval 3 tầng** (Synthetic vs Human Real-Query vs Multi-Hop)

---

## 5. Mở rộng Schema JSON (Tương thích ngược 100% với v1.0)

Để không làm gãy code ở GĐ 5 (`retriever.py`) và GĐ 6 (RAFT), mọi cột cũ của `train.jsonl` / `test.jsonl` được **giữ nguyên**, chỉ bổ sung 4 cột chuẩn hóa:

| Cột mới | Kiểu dữ liệu | Ý nghĩa |
| :--- | :--- | :--- |
| `evidence_chunk_ids` | `list[str]` | Danh sách toàn bộ `chunk_id` cần thiết để trả lời (`[chunk_id]` với single-hop; `[cid_1, cid_2, ...]` với multi-hop). |
| `hop_type` | `"single_hop" \| "multi_hop"` | Phân loại câu hỏi đơn điều luật hay đa điều luật. |
| `query_origin` | `"synthetic" \| "human_authored" \| "human_style_expanded"` | Minh bạch nguồn gốc từng câu hỏi (phục vụ báo cáo khoa học & Dataset Card). |
| `lexical_overlap` | `float` (`0.0` – `1.0`) | Tỷ lệ trùng lặp token giữa câu hỏi và `raw_text` gốc (đo mức độ tự nhiên / khó của truy vấn). |

---

## 6. Tiêu chí Nghiệm thu Bản Nâng cấp (v2.0)

| Tiêu chí | Ngưỡng mục tiêu |
| :--- | :--- |
| Độ phủ cấp Điều trên 11 văn bản | **100,00%** (`2.614 / 2.614 Điều`) |
| Rò rỉ dữ liệu Train vs Test (cả Single-hop, Human & Multi-hop) | **0%** (`0` chunk trùng, `0` Điều trùng) |
| Câu hỏi tự quy chiếu mờ (`tội này`, `quy định này`, `luật này`...) | **0 mẫu** (`0,0%`) |
| Số lượng câu hỏi thật do tác giả tự gõ (`test_real_queries.jsonl`) | **30 – 50 câu** (lexical overlap tự nhiên **< 55%**) |
| Số lượng mẫu đa điều luật (`multi_hop`) | **300 – 500 mẫu** (100% trích dẫn đủ ≥ 2 Điều luật) |
| Kết quả thẩm định tay của tác giả (`spot_check_50.csv`) | **≥ 95%** câu trả lời đúng pháp lý & khớp nguyên văn |
| Bộ câu hỏi ngoài phạm vi (`test_abstention.jsonl`) | **20 – 30 câu** (phục vụ đo `Abstention Rate` ở GĐ 7) |
