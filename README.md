# Vietnam Legal AI — Hệ thống Trợ lý Pháp lý Việt Nam (Hybrid RAG + RAFT QLoRA)

[![Pipeline](https://img.shields.io/badge/Pipeline-ELT%20%2B%20Hybrid%20RAG%20%2B%20RAFT%20QLoRA-blue)](#2-kiến-trúc-hệ-thống-end-to-end)
[![Legal Corpus](https://img.shields.io/badge/Corpus-11%20Văn%20bản%20%7C%202.614%20Điều%20%7C%205.501%20Chunks-brightgreen)](#4-thống-kê-dữ-liệu--kiểm-định-chất-lượng)
[![QA Dataset](https://img.shields.io/badge/QA%20Dataset-6.519%20Samples%20%7C%20100%25%20Article%20Coverage%20%7C%20100%25%20Numeric%20Grounded-orange)](#4-thống-kê-dữ-liệu--kiểm-định-chất-lượng)
[![Hybrid Retrieval](https://img.shields.io/badge/Hybrid%20RRF-Chunk%20R%405%2096.73%25%20%7C%20Article%20R%405%2097.32%25-success)](#43-kết-quả-nghiệm-thu-giai-đoạn-5--hybrid-retrieval-672-mẫu-test)

> **Tóm tắt:** Dự án xây dựng một pipeline **End-to-End Legal AI** cho hệ thống văn bản quy phạm pháp luật Việt Nam — từ thu thập dữ liệu, phân đoạn phân cấp theo cấu trúc pháp lý, trích xuất tri thức có cấu trúc, sinh dữ liệu Hỏi–Đáp đa phong cách, đến truy xuất lai (**Hybrid Search: FAISS + BM25 + RRF**) và tinh chỉnh mô hình ngôn ngữ lớn (**Qwen2.5-7B-Instruct QLoRA**) theo phương pháp **RAFT**. Hệ thống được thiết kế tối ưu để tái lập (reproducible) trên máy cá nhân (CPU) kết hợp Google Colab Pro (GPU T4/L4/A100).

---

## 1. Bối cảnh & Bài toán nghiên cứu (Problem Statement)

Xây dựng hệ thống hỏi đáp pháp lý (Legal Question Answering) cho tiếng Việt đối mặt với 4 thách thức kỹ thuật cốt lõi mà các pipeline RAG thông thường thường thất bại:

1. **Đứt gãy cấu trúc pháp lý khi cắt cố định:** Cắt văn bản theo cửa sổ ký tự cố định làm tách rời tiêu đề `Điều`, câu dẫn và các `Khoản`/`Điểm`, dẫn đến mất ngữ cảnh chế tài.
2. **Lệch phân phối từ vựng và truy vấn (*Lexical & Query Distribution Mismatch*):** Văn bản luật sử dụng ngôn ngữ quy phạm hàn lâm, trong khi người dân đặt câu hỏi siêu ngắn, không chủ ngữ, khẩu ngữ và thường thiếu dữ kiện (*underspecified*) như *"vượt đèn vàng có bị phạt không?"* hay *"vô ý làm thương bạn phạt sao?"*.
3. **Ảo giác số liệu pháp lý (*Hallucination*):** Các mô hình ngôn ngữ nhỏ dễ suy diễn sai mức phạt tiền, khung án tù hoặc tự bịa số điều luật khi truy xuất chứa tài liệu nhiễu.
4. **Rò rỉ dữ liệu đánh giá (*Data Leakage*):** Chia ngẫu nhiên tập Train/Test theo từng câu hỏi khiến các câu hỏi thuộc cùng một Điều luật xuất hiện ở cả hai tập, gây ra điểm đánh giá ảo.

---

## 2. Kiến trúc hệ thống End-to-End

```mermaid
flowchart LR
    P1["GĐ 1: Crawl ELT<br/>src/data/crawl.py<br/>(ĐÃ XONG)"] --> P2["GĐ 2: Structural Chunking<br/>src/data/chunk.py<br/>(ĐÃ XONG: 5.501 chunks)"]
    P2 --> P3["GĐ 3: LLM Structuring<br/>src/data/extract_schema.py<br/>(ĐÃ XONG: legal_kb.jsonl)"]
    P3 --> P4["GĐ 4 & 4.5: QA Gen + Curation<br/>generate_qa.py + curate_qa.py<br/>(ĐÃ XONG: 6.519 Q&A | 100% Điều)"]
    P3 --> P5["GĐ 5: Hybrid Retrieval<br/>FAISS (bge-m3) + BM25 + RRF<br/>(ĐÃ XONG: R@5 = 96.73%)"]
    P4 --> P6["GĐ 6: RAFT QLoRA<br/>Qwen2.5-7B-Instruct (Colab Pro)<br/>(Kế tiếp)"]
    P5 --> P6
    P5 --> P7["GĐ 7: Evaluation & Gradio App<br/>Recall@5, Yes/No F1, Numeric<br/>(Kế tiếp)"]
    P6 --> P7
```

### Tiến độ các giai đoạn

| Giai đoạn | Module chính | Trạng thái | Kết quả / Mục tiêu |
| :--- | :--- | :---: | :--- |
| **GĐ 1 — Thu thập dữ liệu (ELT)** | `src/data/crawl.py` | Hoàn thành | 11 văn bản luật (2.614 Điều) trích xuất từ nguồn mở `vbpl.vn` trên Hugging Face. |
| **GĐ 2 — Phân đoạn phân cấp** | `src/data/chunk.py` | Hoàn thành | 5.501 chunks theo cây `Phần → Chương → Mục → Điều → Khoản` kèm contextual header. |
| **GĐ 3 — Trích xuất Schema** | `src/data/extract_schema.py` | Hoàn thành | 5.501 bản ghi `legal_kb.jsonl` (mức phạt tiền, án tù, hình phạt bổ sung, từ khóa). |
| **GĐ 4 — Sinh dữ liệu Q&A** | `src/data/generate_qa.py` | Hoàn thành | 4.541 cặp Q&A ban đầu (Stratified Sampling, Multi-Style ALQAC/IRAC/RAFT). |
| **GĐ 4.5 — Tinh lọc & Phủ Điều** | `src/data/curate_qa.py`, `export_hf_dataset.py` | Hoàn thành | **6.519 mẫu tinh hoa** (`train`: 5.847, `test`: 672), phủ **100% Điều (`2.614/2.614`)**, **100% Numeric Grounding**, **0% leakage**. |
| **GĐ 4.6 — Nâng cấp Chuẩn Con người (v2.0)** | `prepare_human_kit.py`, `generate_gforms_script.py`, `upgrade_dataset.py` | Đang triển khai (Xong Pha 2A) | Thu **67 câu hỏi thật từ 6 người** (`overlap = 52,3%` vs `76,4%` synthetic), triage ViLexNorm Dual-View (57 QA + 10 style exemplars); kế tiếp mở rộng Low-Overlap `< 55%` & Multi-Hop. |
| **GĐ 5 — Truy xuất lai (Hybrid RAG)** | `src/retrieval/*`, `notebooks/encode_bge_m3_colab.ipynb` | Hoàn thành | `BAAI/bge-m3` (`FAISS IndexFlatIP`) + `BM25Okapi` + `RRF (k=60)` đạt **Chunk R@5 = 96,73%**, **Article R@5 = 97,32%** (PASS ≥ 85%). |
| **GĐ 6 — Fine-tuning RAFT QLoRA** | `notebooks/train_qwen_colab.ipynb` | Kế tiếp | `Qwen2.5-7B-Instruct` 4-bit (Unsloth, `r=16, alpha=32`) với Oracle + Hard Negatives. |
| **GĐ 7 — Đánh giá & Demo Web** | `src/eval/`, `app.py` | Kế hoạch | Chấm đa tầng (Retrieval + Generation) & giao diện Gradio 2 cột kèm bảng metadata. |

---

## 3. Cơ sở học thuật & Phương pháp luận (Academic Foundations)

Thiết kế dữ liệu và huấn luyện của dự án kế thừa trực tiếp từ các công trình nghiên cứu đã công bố:

* **RAFT — Retrieval-Augmented Fine-Tuning** (*Zhang et al., UC Berkeley, `arXiv:2403.10131`*): Đóng gói ngữ cảnh huấn luyện gồm $P\%$ mẫu *(1 Oracle + 4 Hard-Negative Distractors)* và $(1-P)\%$ mẫu *(chỉ Distractors → từ chối trả lời)* kết hợp trích dẫn nguyên văn ngắn (*verbatim citation*) nhằm triệt tiêu ảo giác.
* **LegalBench & LegalBench-RAG** (*Guha et al., Stanford, NeurIPS 2023, `arXiv:2308.11462`*; *Pipitone & Alami, `arXiv:2408.10343`*): Chuẩn hóa cấu trúc lập luận pháp lý theo khung **IRAC** (*Conclusion → Rule → Application*) và đánh giá tách bạch tầng Retrieval với tầng Generation.
* **DISC-LawLLM** (*Yue et al., Fudan University, `arXiv:2309.11325`*): Áp dụng cấu trúc tam đoạn luận pháp lý (*Legal Syllogism*) trong câu trả lời mẫu.
* **SaulLM-7B** (*Colombo et al., `arXiv:2403.03883`*) & **ALQAC / VLSP-LegalSLM**: Tách rạch ròi bài toán Legal QA tiếng Việt thành **Yes/No** và **Free-Text**; áp dụng LoRA trên toàn bộ 7 lớp linear với cấu hình `r = 16, lora_alpha = 32`.
* **LIMA** (*Zhou et al., NeurIPS 2023*), **AlpaGasus** (*Chen et al., ICLR 2024*) & **DEITA** (*Liu et al., ICLR 2024*): Lọc nhiễu, chuẩn hóa câu hỏi và cân bằng đa dạng lĩnh vực/nhãn có bảo vệ độ phủ (*Coverage-Protected Pruning*) ở Giai đoạn 4.5.
* **Authentic vs. Synthetic Query Distribution & Vietnamese Colloquial NLP** (*MS MARCO, Zalo Legal Retrieval*; **ViLexNorm** *Nguyen et al., EACL 2024, `arXiv:2401.16403`*; **VlogQA** *NLP@UIT*; **CSConDa / EduCoQA** *Nguyen & Quan et al., ACL Anthology*): Thiết kế phân bổ 3 phong cách truy vấn, chuẩn hóa chính tả nhẹ Dual-View (`question_raw` + `question` giữ nguyên khẩu ngữ) và học văn phong từ câu hỏi thật của cộng tác viên để giảm *Cross-Register Lexical Mismatch*.

---

## 4. Thống kê Dữ liệu & Kiểm định Chất lượng

### 4.1. Kho văn bản pháp luật (`data/structured/legal_kb.jsonl`)
Bao gồm **11 văn bản quy phạm pháp luật** thuộc 4 lĩnh vực (**2.614 Điều** → **5.501 chunks**):
* **Hình sự & Dân sự:** Bộ luật Dân sự 2015 (`91/2015/QH13`), Bộ luật Hình sự 2015 (`100/2015/QH13`), Bộ luật Tố tụng hình sự 2015 (`101/2015/QH13`).
* **Giao thông:** Luật Trật tự, an toàn giao thông đường bộ 2024 (`36/2024/QH15`), Luật Đường bộ 2024 (`35/2024/QH15`), Nghị định xử phạt giao thông (`168/2024/NĐ-CP`).
* **Kinh tế:** Luật Doanh nghiệp 2020 (`59/2020/QH14`), Luật Thương mại 2005 (`36/2005/QH11`), Luật Đầu tư 2025 (`143/2025/QH15`).
* **Y tế:** Luật Khám bệnh, chữa bệnh 2023 (`15/2023/QH15`), Luật Phòng bệnh 2025 (`114/2025/QH15`).

Phân loại chế tài trong `legal_kb.jsonl`: **670** chunks có khung án tù (`prison_range`), **536** chunks có khung phạt tiền (`fine_range`), **4.277** chunks quy định chung/thủ tục.

### 4.2. Bộ dữ liệu Hỏi–Đáp sau Giai đoạn 4.5 (`data/dataset/`)
Sau quy trình sinh Q&A đa phong cách, sinh bù phủ toàn diện điều luật, Query Rewriting và cân bằng DEITA có bảo vệ độ phủ (**Stratified Group Split 90/10 theo cấp Điều**):

| Chỉ số kiểm định (Data QA Audit) | Kết quả thực tế |
| :--- | :--- |
| Tổng số mẫu tinh hoa (`train` / `test`) | **6.519 mẫu** (`5.847` train / `672` test) |
| Độ phủ cấp Điều trên toàn bộ 11 bộ luật | **2.614 / 2.614 Điều (`100,0%`)** *(11/11 luật đạt 100%)* |
| Rò rỉ dữ liệu (`chunk_id` & cấp `Điều`) | **0%** (`0` chunk trùng, `0` Điều trùng) |
| Định dạng chuẩn 3 phần IRAC xuống dòng | **100,0%** (`6.519 / 6.519`) |
| Độ chính xác con số phạt tiền / án tù (*Numeric Grounding*) | **100,0%** (`1.163 / 1.163` khớp nguyên bản `raw_text`) |
| Tỷ lệ chứa trích dẫn nguyên văn `"..."` (*RAFT Citation*) | **78,5%** (`5.118 / 6.519`) |
| Cân bằng nhãn `Yes/No` (`"Có"` / `"Không"`) | **62,2% / 37,8%** (`1.731` / `1.051`) |
| Lỗi câu hỏi quá dài (> 25 từ) / tự quy chiếu / trùng lặp | **0 / 0 / 0** |
| Phân bổ `question_type` | `yes_no`: 2.782 · `statute_lookup`: 2.574 · `prison_inquiry`: 647 · `fine_inquiry`: 516 |
| Phân bổ `query_style` | `short_colloquial`: 47,0% · `casual_scenario`: 43,7% · `formal_lookup`: 9,2% |

### 4.3. Kết quả nghiệm thu Giai đoạn 5 — Hybrid Retrieval (672 mẫu `test.jsonl`)

| Phương pháp | Chunk R@1 | Chunk R@3 | **Chunk R@5 (Gate ≥ 85%)** | Chunk R@10 | Chunk MRR@5 | Article R@5 | Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25-only` (`BM25Okapi`) | 71,88% | 89,58% | **93,90%** | 96,73% | 0.8101 | 95,83% | 18,96 ms |
| `Dense-only` (`BAAI/bge-m3` FAISS) | 73,21% | 90,62% | **94,79%** | 97,62% | 0.8230 | 95,98% | 1,54 ms |
| **`Hybrid RRF (k=60)`** | **76,93%** | **93,15%** | **96,73%** | **98,21%** | **0.8531** | **97,32%** | 20,53 ms |

---

## 5. Cấu trúc thư mục dự án

```text
project/
├── docs/
│   ├── pipeline_design.md               # Thiết kế End-to-End Pipeline & cơ sở học thuật
│   ├── qa_prompt_spec.md                # Đặc tả Prompt, Taxonomy & Schema Q&A (GĐ 4)
│   ├── qa_data_generation_guide.md      # Quy trình sinh, hậu kiểm & chia tập Q&A (GĐ 4)
│   ├── phase4_qa_evaluation_report.md   # Báo cáo thực hiện & kiểm định GĐ 4 và 4.5
│   ├── dataset_upgrade_roadmap.md       # Lộ trình nâng cấp Dataset v2.0 (GĐ 4.6)
│   └── human_centric_dataset_upgrade.md # Chuẩn hóa ngôn ngữ con người (ViLexNorm) & kết quả Pha 2A
├── src/
│   ├── data/
│   │   ├── crawl.py                     # GĐ 1: Thu thập & làm sạch văn bản luật (.docx)
│   │   ├── chunk.py                     # GĐ 2: Regex Hierarchical Chunking (Phần->Chương->Mục->Điều->Khoản)
│   │   ├── extract_schema.py            # GĐ 3: Micro-batching Gemini Structured Outputs -> legal_kb.jsonl
│   │   ├── generate_qa.py               # GĐ 4: Stratified Sampling, Multi-Style QA Gen & Group Split 90/10
│   │   ├── curate_qa.py                 # GĐ 4.5: Chuẩn hóa, Query Rewriting & phủ 100% Điều luật (LIMA/DEITA)
│   │   ├── prepare_human_kit.py         # GĐ 4.6: Chia 7 gói tình huống đa lĩnh vực (ẩn raw_text) & phiếu chấm tay
│   │   ├── generate_gforms_script.py    # GĐ 4.6: Sinh Google Apps Script 1-Link Router tạo 7 Google Forms
│   │   ├── upgrade_dataset.py           # GĐ 4.6: Triage câu hỏi con người, Low-Overlap (<55%) & Multi-Hop QA
│   │   └── export_hf_dataset.py         # Đóng gói & đăng Hugging Face Hub (qa + corpus, cc-by-nc-4.0)
│   └── retrieval/
│       ├── text_utils.py           # GĐ 5: Chuẩn hóa tên luật có dấu, index_text & tokenizer pháp lý
│       ├── build_index.py          # GĐ 5: Dựng Docstore + BM25 + FAISS IndexFlatIP (--from-embeddings)
│       └── retriever.py            # GĐ 5: Hybrid Retriever (RRF k=60) & CLI nghiệm thu Recall@5
├── notebooks/
│   └── encode_bge_m3_colab.ipynb   # GĐ 5: Encode BAAI/bge-m3 trên GPU Colab Pro
├── luat_clean_docx/                # 11 văn bản luật .docx đã chuẩn hóa
├── data/
│   ├── structured/
│   │   └── legal_kb.jsonl          # 5.501 bản ghi tri thức pháp lý có cấu trúc
│   └── dataset/
│       ├── train.jsonl             # 5.847 mẫu huấn luyện (90%)
│       ├── test.jsonl              # 672 mẫu kiểm thử sạch (10%)
│       └── qa_stats.json           # Báo cáo kiểm định tự động (100% độ phủ Điều)
├── .env.example                    # Mẫu biến môi trường (GEMINI_API_KEY, GEMINI_MODEL, HF_TOKEN)
├── .gitignore
└── README.md
```

---

## 6. Hướng dẫn cài đặt & Tái lập Pipeline

### 6.1. Cài đặt môi trường
Yêu cầu Python 3.10+ và cấu hình API key từ [Google AI Studio](https://aistudio.google.com/apikey):

```powershell
pip install python-docx beautifulsoup4 pandas pyarrow requests pydantic google-genai python-dotenv
```

Tạo file `.env` từ file mẫu:
```powershell
Copy-Item .env.example .env
# Mở .env và điền GEMINI_API_KEY của bạn
```

### 6.2. Chạy từng giai đoạn (tất cả đều hỗ trợ Checkpoint / Resume)

```powershell
# Giai đoạn 1: Thu thập & chuẩn hóa văn bản luật -> luat_clean_docx/
python src/data/crawl.py

# Giai đoạn 2: Chia nhỏ phân cấp theo cấu trúc luật -> luat_chunks/all_chunks.jsonl
python src/data/chunk.py --strategy hybrid --max-dieu-chars 1200

# Giai đoạn 3: Trích xuất Schema có cấu trúc (micro-batch 6 chunks/request) -> data/structured/legal_kb.jsonl
python src/data/extract_schema.py --batch-size 6

# Giai đoạn 4: Sinh Q&A đa phong cách, hậu kiểm & Group Split 90/10 -> data/dataset/
python src/data/generate_qa.py --batch-size 4 --workers 2

# Giai đoạn 4.5: Tinh lọc, viết lại câu hỏi dài/lộ Điều & phủ 100% Điều luật
python src/data/curate_qa.py --fill-batch-size 6 --rewrite-batch-size 10 --workers 2

# Giai đoạn 4.6: Human-in-the-Loop Kit (7 gói Google Forms) & nâng cấp Dataset chuẩn ngôn ngữ con người
python src/data/prepare_human_kit.py --split-by mixed --num-packs 7
python src/data/generate_gforms_script.py
python src/data/upgrade_dataset.py --phase triage --batch-size 6 --workers 2
python src/data/upgrade_dataset.py --phase all --workers 2

# Giai đoạn 5: Dựng Hybrid Search (BM25 + FAISS từ embeddings Colab Pro) & nghiệm thu Recall@5
python src/retrieval/build_index.py --from-embeddings data/index/kb_embeddings.npy
python src/retrieval/retriever.py --eval-test data/dataset/test.jsonl --query-embeddings data/index/test_query_embeddings.npy

# Đóng gói & (tùy chọn) đăng dataset lên Hugging Face Hub (đọc HF_TOKEN từ .env)
python src/data/export_hf_dataset.py
python src/data/export_hf_dataset.py --push
```

---

## 7. Tài liệu kỹ thuật chi tiết
* [Thiết kế tổng thể Pipeline (`docs/pipeline_design.md`)](./docs/pipeline_design.md)
* [Đặc tả Prompt & Schema Q&A (`docs/qa_prompt_spec.md`)](./docs/qa_prompt_spec.md)
* [Quy trình Tạo & Kiểm định Dữ liệu Q&A (`docs/qa_data_generation_guide.md`)](./docs/qa_data_generation_guide.md)
* [Báo cáo Thực hiện & Kiểm định GĐ 4 & 4.5 (`docs/phase4_qa_evaluation_report.md`)](./docs/phase4_qa_evaluation_report.md)
* [Lộ trình Nâng cấp Dataset v2.0 (`docs/dataset_upgrade_roadmap.md`)](./docs/dataset_upgrade_roadmap.md)
* [Chuẩn hóa & Nâng cấp Dataset Theo Ngôn ngữ Con người (`docs/human_centric_dataset_upgrade.md`)](./docs/human_centric_dataset_upgrade.md)

---

## 8. Tuyên bố miễn trừ trách nhiệm (Disclaimer)
Hệ thống được xây dựng phục vụ mục đích **nghiên cứu học thuật và thử nghiệm kỹ thuật AI trong lĩnh vực pháp lý**. Các câu trả lời do mô hình tạo ra chỉ mang tính chất tham khảo, không thay thế tư vấn pháp lý chính thức của luật sư hoặc cơ quan nhà nước có thẩm quyền.
