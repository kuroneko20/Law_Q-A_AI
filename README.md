# Vietnam Legal AI — Hệ thống Trợ lý Pháp lý Việt Nam (Hybrid RAG + RAFT QLoRA)

[![Architecture](https://img.shields.io/badge/Architecture-2%20Pipelines%20%7C%20Data%20Engineering%20%2B%20RAG%20%26%20RAFT%20QLoRA-blue)](#2-kiến-trúc-2-pipeline-end-to-end)
[![Legal Corpus](https://img.shields.io/badge/Corpus-11%20Văn%20bản%20%7C%202.614%20Điều%20%7C%205.501%20Chunks-brightgreen)](#4-thống-kê-dữ-liệu--kiểm-định-chất-lượng)
[![QA Dataset v2.1](https://img.shields.io/badge/Dataset%20v2.1-6.997%20Samples%20%7C%20100%25%20Điều%20%7C%20Human--in--the--Loop-orange)](#4-thống-kê-dữ-liệu--kiểm-định-chất-lượng)
[![Hybrid Retrieval](https://img.shields.io/badge/Hybrid%20RRF%20v2.1-Chunk%20R%405%2095.92%25%20%7C%20Real%2084.62%25%20%7C%20Art%20R%405%2096.65%25-success)](#43-kết-quả-nghiệm-thu-stage-6--hybrid-retrieval-dataset-v21)
[![RAFT QLoRA](https://img.shields.io/badge/RAFT%20QLoRA-Qwen2.5--7B%20%7C%20eval__loss%200.2220-blueviolet)](#44-kết-quả-nghiệm-thu-stage-7--raft-qlora-fine-tuning-qwen25-7b-instruct)
[![Stage 8 Eval](https://img.shields.io/badge/Stage%208%20Eval-100%25%20IRAC%20%7C%20100%25%20Abstention%20%7C%20%2B15.2%25%20Numeric-brightgreen)](#45-kết-quả-đánh-giá-đa-tầng-stage-8--base-qwen25-7b-vs-raft-qlora)

> **Tóm tắt:** Dự án xây dựng hoàn chỉnh **2 Pipeline độc lập, tái lập 100%** cho hệ thống **Trợ lý Pháp lý AI Việt Nam** trên **máy cá nhân (CPU)** kết hợp **Google Colab Pro (GPU T4 / L4 / A100)**:
> - **Pipeline I — Data Engineering & Human-Centric Dataset Creation (Stage 1 → 5):** Thu thập, phân đoạn cấu trúc pháp lý, trích xuất schema, sinh Q&A phủ 100% Điều luật, và chuẩn hóa theo ngôn ngữ con người (Human-in-the-Loop, Low-Overlap, Multi-Hop, ViLexNorm, Human Spot-Check & Answer Polishing).
> - **Pipeline II — Hybrid RAG, RAFT QLoRA Training & Evaluation (Stage 6 → 8):** Xây dựng Hybrid Retrieval (`BAAI/bge-m3` FAISS + `BM25` + `RRF`), đóng gói ngữ cảnh `RAFT` & Fine-tune `Qwen2.5-7B-Instruct` QLoRA, đánh giá đa tầng và triển khai ứng dụng Demo Web `Gradio`.

---

## 1. Bối cảnh & Bài toán Nghiên cứu (Problem Statement)

Xây dựng hệ thống hỏi đáp pháp lý tiếng Việt (Vietnamese Legal QA) đối mặt với 4 thách thức kỹ thuật cốt lõi mà các pipeline RAG thông thường dễ thất bại:

1. **Đứt gãy cấu trúc pháp lý khi cắt cố định:** Cắt văn bản theo cửa sổ ký tự cố định làm tách rời tiêu đề `Điều`, câu dẫn và các `Khoản`/`Điểm`, gây mất ngữ cảnh chế tài.
2. **Lệch phân phối từ vựng và thanh ghi (*Cross-Register Lexical Mismatch*):** Văn bản luật dùng ngôn ngữ quy phạm hàn lâm, trong khi người dân đặt câu hỏi siêu ngắn, lược chủ ngữ, khẩu ngữ, viết tắt/nhầm dấu (*"đèn nhá"*, *"ko"*, *"đc"*, *"vay xã hội đen"*) và thường thiếu dữ kiện (*underspecified*) hoặc nối chéo nhiều văn bản (*multi-hop*).
3. **Ảo giác số liệu pháp lý (*Hallucination*):** Mô hình ngôn ngữ nhỏ dễ bịa sai mức phạt tiền, khung án tù hoặc số điều luật khi ngữ cảnh truy xuất chứa tài liệu nhiễu.
4. **Rò rỉ dữ liệu đánh giá (*Data Leakage*):** Chia ngẫu nhiên tập Train/Test theo từng câu hỏi khiến các câu thuộc cùng một Điều luật xuất hiện ở cả hai tập, tạo điểm đánh giá ảo.

---

## 2. Kiến trúc 2 Pipeline End-to-End

```mermaid
flowchart TB
    subgraph P1["PIPELINE I: DATA ENGINEERING & HUMAN-CENTRIC DATASET CREATION (ĐÃ HOÀN THÀNH 100%)"]
        direction LR
        S1["Stage 1: Crawl ELT<br/>crawl.py<br/>11 Luật | 2.614 Điều"] --> S2["Stage 2: Structural Chunk<br/>chunk.py<br/>5.501 Chunks"]
        S2 --> S3["Stage 3: Schema Extract<br/>extract_schema.py<br/>legal_kb.jsonl"]
        S3 --> S4["Stage 4: QA Gen & 100% Coverage<br/>generate_qa.py + curate_qa.py<br/>6.519 Q&A | 0% Leakage"]
        S4 --> S5["Stage 5: Human-Centric Upgrade<br/>Human Kit + Forms + Multi-Hop<br/>ViLexNorm + Spot-Check + Polish<br/>Dataset v2.1 (6.997 Samples)"]
    end

    subgraph P2["PIPELINE II: HYBRID RAG, RAFT QLORA TRAINING & EVALUATION (ĐÃ HOÀN THÀNH 100%)"]
        direction LR
        S6["Stage 6: Hybrid Retrieval<br/>FAISS (bge-m3) + BM25 + RRF<br/>(ĐÃ XONG: R@5 = 95.92% v2.1)"] --> S7["Stage 7: RAFT Packing & QLoRA<br/>Qwen2.5-7B-Instruct (Colab L4)<br/>(ĐÃ XONG: eval_loss = 0.2220)"]
        S7 --> S8["Stage 8: Multi-Tier Eval & App<br/>evaluate.py (810) + app.py Gradio<br/>(ĐÃ XONG: 100% Abstention)"]
        S6 --> S8
    end

    S3 --> S6
    S5 --> S7
    S5 --> S8
```

### Tiến độ 2 Pipeline

#### Pipeline I — Xây dựng & Chuẩn hóa Bộ dữ liệu (`Dataset v2.1`)
| Giai đoạn | Module chính | Trạng thái | Kết quả thực tế |
| :--- | :--- | :---: | :--- |
| **Stage 1 — Thu thập dữ liệu (ELT)** | `src/corpus/crawl.py` | Hoàn thành | 11 văn bản luật (2.614 Điều) sạch sang `.docx` từ nguồn mở `vbpl.vn`. |
| **Stage 2 — Phân đoạn phân cấp** | `src/corpus/chunk.py` | Hoàn thành | 5.501 chunks theo cây `Phần → Chương → Mục → Điều → Khoản` kèm contextual header. |
| **Stage 3 — Trích xuất Schema** | `src/corpus/extract_schema.py` | Hoàn thành | 5.501 bản ghi `legal_kb.jsonl` (mức phạt tiền, án tù, hình phạt bổ sung, từ khóa). |
| **Stage 4 — Sinh Q&A & Phủ 100% Điều** | `src/qa/generate_qa.py`, `src/qa/curate_qa.py` | Hoàn thành | 6.519 mẫu cơ sở phủ **100% (`2.614/2.614`) Điều**, 0% leakage, 100% IRAC & Numeric Grounding. |
| **Stage 5 — Chuẩn hóa Ngôn ngữ Con người & Kiểm định** | `src/curation/*` (`prepare_human_kit`, `generate_gforms_script`, `upgrade_dataset`, `humanize_dataset`, `build_spot_check_ui`, `polish_answers`, `export_hf_dataset`) | Hoàn thành | **Dataset v2.1 (6.997 mẫu)**: thu **67 câu thật từ 6 người** (Google Forms 1-Link Router), mở rộng Low-Overlap + **326 câu Multi-Hop**, **27,45% human-style** + **12% nhiễu ViLexNorm** (Per-Article Guard), chấm tay 50 mẫu (**94% Pass+Minor**) & vá 4 lỗi hệ thống phần trả lời. |

#### Pipeline II — Hybrid Retrieval, Huấn luyện RAFT QLoRA & Đánh giá
| Giai đoạn | Module chính | Trạng thái | Kết quả / Mục tiêu |
| :--- | :--- | :---: | :--- |
| **Stage 6 — Truy xuất lai (Hybrid RAG)** | `src/retrieval/*`, `notebooks/encode_bge_m3_colab.ipynb` | Hoàn thành | `BAAI/bge-m3` (`FAISS IndexFlatIP`) + `BM25Okapi` + `RRF (k=60)` trên v2.1 đạt **`test` Chunk R@5 = 95,92% / Art R@5 = 96,65%** (PASS ≥ 85%), **`test_real_queries` Any@5 = 84,62% / Art@5 = 88,46%**, **`test_multihop` Dense Full-Ev@5 = 46,34%**. |
| **Stage 7 — Đóng gói RAFT & Fine-tuning QLoRA** | `src/training/*`, `notebooks/train_qwen_colab.ipynb` | Hoàn thành | Đóng gói `train_raft` (**5.929**) & `val_raft` (**314**, 0% leakage, 84% Oracle : 16% Abstention, `0% > 4096` tokens) & train `Qwen2.5-7B-Instruct` QLoRA (`r=16, alpha=32`, Colab L4 `bf16`, 2 epochs = 742 steps) đạt **`best eval_loss = 0.2220`**, `gap = 0.0474` (0% overfit), Adapter `161,5 MB`. |
| **Stage 8 — Đánh giá Đa tầng & Demo Web** | `src/eval/*`, `notebooks/eval_qwen_colab.ipynb`, `app.py` | Hoàn thành | Đối chứng **Base vs RAFT (`bf16` gốc + LoRA PEFT)** trên **810 mẫu**: **`100%`** IRAC, **`0%`** Year-Glitch/CJK, **`100%`** True Abstention (`+50%` vs Base), Yes/No F1 **`89,47%`** (`+10,01%`), Numeric Factuality **`85,61%`** (`+15,16%`) & Demo Web Gradio 2 cột (`app.py`). |

---

## 3. Cơ sở Học thuật & Phương pháp luận (Academic Foundations)

Thiết kế 2 pipeline kế thừa trực tiếp từ các công trình nghiên cứu đã công bố chính thức:

* **RAFT — Retrieval-Augmented Fine-Tuning** (*Zhang et al., UC Berkeley, `arXiv:2403.10131`*): Đóng gói ngữ cảnh huấn luyện gồm $P\%$ mẫu *(1 Oracle + 4 Hard-Negative Distractors)* và $(1-P)\%$ mẫu *(chỉ Distractors → từ chối trả lời)* kết hợp trích dẫn nguyên văn ngắn (*verbatim citation*) nhằm triệt tiêu ảo giác.
* **LegalBench & LegalBench-RAG** (*Guha et al., Stanford, NeurIPS 2023, `arXiv:2308.11462`*; *Pipitone & Alami, `arXiv:2408.10343`*): Chuẩn hóa lập luận **IRAC**, hỗ trợ câu hỏi đa điều luật (`multi_hop`, `evidence_chunk_ids`) và đánh giá tách bạch tầng Retrieval với tầng Generation.
* **DISC-LawLLM** (*Yue et al., Fudan University, `arXiv:2309.11325`*): Áp dụng cấu trúc tam đoạn luận pháp lý (*Legal Syllogism*) trong câu trả lời mẫu.
* **SaulLM-7B** (*Colombo et al., `arXiv:2403.03883`*) & **ALQAC / VLSP-LegalSLM**: Tách rạch ròi bài toán Legal QA tiếng Việt thành **Yes/No** và **Free-Text** (Direct Answer Alignment); áp dụng LoRA trên đủ 7 lớp linear (`r = 16, lora_alpha = 32`).
* **LIMA** (*Zhou et al., NeurIPS 2023*), **AlpaGasus** (*Chen et al., ICLR 2024*) & **DEITA** (*Liu et al., ICLR 2024*): Lọc nhiễu nghiêm ngặt, cân bằng đa dạng có bảo vệ độ phủ (*Coverage-Protected Pruning*) và kiểm định mẫu nhỏ bởi con người (*Human Spot-Check*).
* **Vietnamese Colloquial NLP & Real-World IR** (**ViLexNorm** *Nguyen et al., EACL 2024, `arXiv:2401.16403`*; **VlogQA** *NLP@UIT*; **Which Works Best for Vietnamese? — CSConDa/EduCoQA** *Nguyen & Quan et al., ACL Anthology*; **Zalo Legal Retrieval**): Thiết kế Dual-View (`question_raw` + `question` giữ nguyên khẩu ngữ), mô phỏng có kiểm soát nhiễu bề mặt ViLexNorm trên 12% tập train và học văn phong từ 6 cộng tác viên để giảm *Cross-Register Lexical Mismatch*.

---

## 4. Thống kê Dữ liệu & Kiểm định Chất lượng

### 4.1. Kho văn bản pháp luật (`data/structured/legal_kb.jsonl`)
Bao gồm **11 văn bản quy phạm pháp luật mới (cập nhật tới 2024–2025)** thuộc 4 lĩnh vực (**2.614 Điều** → **5.501 chunks**):
* **Hình sự & Dân sự:** Bộ luật Dân sự 2015 (`91/2015/QH13`), Bộ luật Hình sự 2015 (`100/2015/QH13`), Bộ luật Tố tụng hình sự 2015 (`101/2015/QH13`).
* **Giao thông:** Luật Trật tự, an toàn giao thông đường bộ 2024 (`36/2024/QH15`), Luật Đường bộ 2024 (`35/2024/QH15`), Nghị định xử phạt giao thông (`168/2024/NĐ-CP`).
* **Kinh tế:** Luật Doanh nghiệp 2020 (`59/2020/QH14`), Luật Thương mại 2005 (`36/2005/QH11`), Luật Đầu tư 2025 (`143/2025/QH15`).
* **Y tế:** Luật Khám bệnh, chữa bệnh 2023 (`15/2023/QH15`), Luật Phòng bệnh 2025 (`114/2025/QH15`).

Phân loại chế tài trong `legal_kb.jsonl`: **670** chunks có khung án tù (`prison_range`), **536** chunks có khung phạt tiền (`fine_range`), **4.277** chunks quy định chung/thủ tục.

### 4.2. Bộ dữ liệu Hỏi–Đáp v2.1 sau Stage 5 (`data/dataset/`)

| Chỉ số kiểm định (Data QA Audit — v2.1) | Kết quả thực tế |
| :--- | :--- |
| **Tổng quy mô bộ dữ liệu (4 tập)** | **6.997 mẫu**: `train` (**6.243**) · `test` (**687**) · `test_real_queries` (**26**) · `test_multihop` (**41**) |
| **Độ phủ cấp Điều trên toàn bộ 11 bộ luật** | **2.614 / 2.614 Điều (`100,0%`)** *(11/11 luật đạt 100%)* |
| **Rò rỉ dữ liệu (`train` vs toàn bộ 3 tập `test*`)** | **0%** (`0` chunk trùng, `0` Điều trùng) |
| **Định dạng chuẩn 3 dòng IRAC** | **100,0%** (`6.997 / 6.997`, `0` gãy dòng tiêu đề, `0` rác số cuối dòng `. 1`) |
| **Numeric Grounding (tiền phạt & án tù)** | **100,0%** (`1.253 / 1.253` khớp nguyên bản `raw_text`) |
| **Độ hoàn chỉnh `short_answer` & Tự quy chiếu mờ** | **`0`** `short_answer` rỗng · **`0`** câu tự quy chiếu mờ (`tội này`, `quy định này`...) |
| **Tỷ lệ văn phong con người & Đa điều luật (`train`)** | **27,45%** human-style (`1.714`) · **12,0%** ViLexNorm noise (`749`, `0%` trên test) · **285** mẫu `multi_hop` |
| **Per-Article Balanced Guard (`train` 2.354 Điều)** | **100%** (`2.354/2.354`) Điều đều giữ song song $\ge 1$ câu sạch chuẩn thuật ngữ luật |
| **Thẩm định tay độc lập (`spot_check_50_scored.csv`)** | **94,0% Pass+Minor** (`41 PASS`, `6 MINOR`, `3 FAIL` → đã vá 4 lỗi hệ thống trên toàn bộ 6.997 mẫu) |

### 4.3. Kết quả nghiệm thu Stage 6 — Hybrid Retrieval (Dataset v2.1)

Đánh giá đầy đủ cả 3 phương pháp (`BM25Okapi`, `Dense BAAI/bge-m3`, `Hybrid RRF k=60`) trên toàn bộ **4 lát cắt kiểm thử của Dataset v2.1** (`data/index/retrieval_eval_report_v2.json`):

| Lát cắt đánh giá (Dataset v2.1) | Phương pháp | Chunk R@1 | Any-Hit@5 | Full-Ev@5 | Ev-Recall@5 | Full-Ev@10 | MRR@5 | Article R@5 | Latency (CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test`** *(n=687, Gate ≥ 85%)* | `BM25-only` | 67,83% | 91,56% | 91,56% | 91,56% | 95,20% | 0.7750 | 93,60% | 16,45 ms |
| | `Dense` (`BAAI/bge-m3`) | 71,47% | 94,03% | 94,03% | 94,03% | 97,09% | 0.8096 | 95,20% | 1,39 ms |
| | **`Hybrid RRF (k=60)`** | **74,38%** | **95,92%** | **95,92%** | **95,92%** | **98,11%** | **0.8337** | **96,65%** | 17,11 ms |
| **`test_real_queries`** *(n=26, bản sạch)* | `BM25-only` | 26,92% | 69,23% | 61,54% | 65,38% | 76,92% | 0.4404 | 76,92% | 18,40 ms |
| | `Dense` (`BAAI/bge-m3`) | **53,85%** | 80,77% | **76,92%** | 78,85% | 84,62% | **0.6603** | **88,46%** | 1,40 ms |
| | **`Hybrid RRF (k=60)`** | 50,00% | **84,62%** | **76,92%** | **80,77%** | **88,46%** | 0.6218 | **88,46%** | 21,84 ms |
| **`test_real_queries`** *(n=26, `question_raw` có typo)* | `BM25-only` | 26,92% | 69,23% | 61,54% | 65,38% | 76,92% | 0.4404 | 76,92% | 18,66 ms |
| | `Dense` (`BAAI/bge-m3`) | **57,69%** | 80,77% | **76,92%** | 78,85% | 84,62% | **0.6795** | **88,46%** | 1,40 ms |
| | **`Hybrid RRF (k=60)`** | 53,85% | **84,62%** | **76,92%** | **80,77%** | **88,46%** | 0.6410 | **88,46%** | 21,60 ms |
| **`test_multihop`** *(n=41, đa điều luật)* | `BM25-only` | 56,10% | 80,49% | 21,95% | 51,22% | 36,59% | 0.6606 | **87,80%** | 22,81 ms |
| | **`Dense` (`BAAI/bge-m3`)** | **63,41%** | **82,93%** | **46,34%** | **64,63%** | **63,41%** | **0.7069** | 85,37% | 1,49 ms |
| | `Hybrid RRF (k=60)` | 58,54% | **82,93%** | 36,59% | 59,76% | 58,54% | 0.6870 | **87,80%** | 30,25 ms |

> **Phân tích chuyên sâu:**
> - Trên `test` (687 mẫu), **Hybrid RRF (k=60)** vượt trội hoàn toàn cả BM25 (`+4,36%` R@5) lẫn Dense (`+1,89%` R@5), đạt **95,92%** (PASS cổng ≥ 85%; `fine_inquiry` & `formal_lookup` đạt `100%`).
> - Trên `test_real_queries` (26 câu thật từ 6 cộng tác viên), `BAAI/bge-m3` + Hybrid RRF kéo vọt `Any-Hit@5` từ `69,23%` (BM25) lên **`84,62%` (+15,39%)** và `Article R@5 = 88,46%`, đồng thời giữ vững hiệu năng ngay cả trên bản thô có typo (`question_raw`).
> - Trên `test_multihop` (41 câu đa điều luật), truy xuất 1 lượt bằng BM25 chỉ đạt `Full-Ev@5 = 21,95%`, trong khi Dense (`bge-m3`) đạt **`46,34%`** (`Full-Ev@10 = 63,41%`) — mở ra dư địa rõ rệt cho **Weighted RRF / Cross-Encoder Reranker / Query Decomposition** ở các cải tiến tiếp theo.

### 4.4. Kết quả Nghiệm thu Stage 7 — RAFT QLoRA Fine-tuning (`Qwen2.5-7B-Instruct`)

Huấn luyện trên **Google Colab Pro L4 (24 GB, `bf16`)** với `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`, LoRA 7 lớp linear (`r=16, alpha=32`), `effective_batch_size=16`, `lr=1e-4` (cosine), `train_on_responses_only` (2 epochs = 742 steps):

![Đường cong Train Loss vs Eval Loss Stage 7](./docs/assets/stage7_loss_curve.png)

| Hạng mục nghiệm thu Stage 7 | Kết quả thực đo | Ghi chú |
| :--- | :--- | :--- |
| **Dữ liệu đóng gói RAFT (`pack_raft.py`)** | `train_raft`: **5.929** · `val_raft`: **314** | 95/5 Group Split (0% rò rỉ Điều); `84%` Oracle : `16%` Abstention; `24,49%` Metadata Dropout; `0 / 5.929` mẫu vượt `4096` tokens (`p50=1.546`, `max=3.535`). |
| **Đường hội tụ (`training_log_history.json`)** | **Best `eval_loss = 0.2220`** (Step `742`) | Giảm đơn điệu liên tục qua cả 8 mốc eval (`0.2593 → 0.2220`); `final train_loss = 0.1746`, **`gap = 0.0474`** (không overfit); `grad_norm = 0.34–0.68`. |
| **Thời gian & Artifact** | `5 giờ 14 phút 36 giây` · **`161,5 MB`** LoRA | Lưu tại `models/qwen25_7b_legal_raft_lora/` (gitignored). |
| **Đối chứng 4 ca Base vs RAFT (Cell 6)** | **4 / 4 vượt trội Base** về IRAC, mức phạt & Abstention | Khắc phục hoàn toàn lỗi *Answer Bias* (từ chối 100% chuẩn IRAC ở Ca 3), lỗi lặp vô hạn + xen chữ Trung Quốc của Base (Ca 4) và sai mức phạt Multi-Hop (Ca 2). |

> **Ghi nhận trung thực chuyển sang Stage 8** *(chi tiết tại [`docs/stage7_training_forecast_and_criteria.md`](./docs/stage7_training_forecast_and_criteria.md))* :
> 1. Cả Base lẫn RAFT đều xuất hiện lỗi vỡ chữ số năm (`2024 → 224 / 2022 / 2224`) ở 2/4 ca khi suy luận qua **4-bit NF4 + Unsloth fast inference** → **đã được xác minh & xóa sổ hoàn toàn (`0 / 810`) ở Stage 8** khi suy luận bằng **`Qwen2.5-7B-Instruct` bản `bfloat16` gốc + LoRA PEFT**.
> 2. Ở ca Multi-Hop, model trả lời đúng mức phạt `10–20 triệu` nhưng mới trích dẫn `1/2` Điều → đã đo định lượng đầy đủ *Full-Citation* vs *Partial-Citation* trên 41 câu `test_multihop.jsonl` ở Stage 8.

### 4.5. Kết quả Đánh giá Đa tầng Stage 8 — `Base Qwen2.5-7B` vs `RAFT QLoRA` (`n = 810` mẫu)

Suy luận đối chứng trên **`Qwen/Qwen2.5-7B-Instruct` (`bfloat16` gốc) + PEFT LoRA** qua [`notebooks/eval_qwen_colab.ipynb`](./notebooks/eval_qwen_colab.ipynb) và chấm tự động bằng [`src/eval/evaluate.py`](./src/eval/evaluate.py) (chi tiết đầy đủ tại [`docs/stage8_evaluation_report.md`](./docs/stage8_evaluation_report.md)):

| Chỉ số định lượng trọng tâm | **Base Qwen2.5-7B** | **RAFT QLoRA** | Delta (`RAFT − Base`) | Ghi chú trung thực |
| :--- | :---: | :---: | :---: | :--- |
| **IRAC 3-Part Compliance (`810` mẫu)** | `99,42%` *(OOS `70%`)* | **`100,00%`** | `+0,58%` | Khớp chuẩn 3 phần trên mọi lát cắt. |
| **Clean Output & Year-Glitch (`810` mẫu)** | `99,85%` (`1` CJK) | **`100,00%` (`0` lỗi)** | `+0,15%` | Xóa sổ 100% lỗi vỡ số năm từ 4-bit Unsloth. |
| **True Abstention (`test_abstention`, n=30)** | `50,00%` (`15/30`) | **`100,00%` (`30/30`)** | **`+50,00%`** | Không bịa đặt luật ngoài 11 bộ luật; từ chối thêm `30,23%` ca Retrieval Miss (Base `0%`). |
| **Yes/No Macro-F1 / Acc (`test` full-hit, n=274)** | `79,46%` / `75,18%` | **`89,47%` / `86,13%`** | **`+10,01%` / `+10,95%`** | Đạt chuẩn mục tiêu ALQAC Task 2 (`test_multihop` E2E cũng tăng `+19,46%` F1). |
| **Numeric Factuality (`test` full-hit, n=132)** | `70,45%` | **`85,61%`** | **`+15,16%`** | Vượt trội Base về độ chính xác tiền phạt & án tù. |
| **Exact Statute+Year (`test` full-hit, n=659)** | `91,35%` | **`89,38%`** | `-1,97%` | Chênh nhẹ do `5,31%` False Refusal (trên các ca trả lời đạt `94,4%`). |
| **False Refusal (`test` / `test_real` full-hit)** | `0,61%` / `0,00%` | `5,31%` / **`40,00%`** | `+4,70%` / `+40,00%` | **Trade-off ghi nhận rõ:** `16%` Abstention khiến model quá thận trọng trên câu khẩu ngữ ngắn (`test_real`) → định hướng tinh chỉnh xuống `8–10%` ở v2.2. |

---

## 5. Cấu trúc Thư mục Dự án

```text
project/
├── docs/
│   ├── assets/
│   │   └── stage7_loss_curve.png        # Đồ thị Train Loss vs Eval Loss thực đo Stage 7 (L4, 742 steps)
│   ├── pipeline_design.md               # Thiết kế 2 Pipeline End-to-End (Stage 1->8) & cơ sở học thuật
│   ├── qa_prompt_spec.md                # Đặc tả Prompt, Taxonomy & Schema Q&A (Stage 4)
│   ├── qa_data_generation_guide.md      # Quy trình sinh, hậu kiểm & chia tập Q&A (Stage 4)
│   ├── phase4_qa_evaluation_report.md   # Báo cáo kiểm định Stage 4
│   ├── stage5_human_centric_dataset_v2.md # Báo cáo tổng hợp Stage 5 (Human-in-the-Loop, Spot-Check, Answer Polishing & v2.1)
│   ├── stage7_raft_qlora_plan.md        # Kế hoạch kỹ thuật Stage 7 (RAFT Packing & QLoRA Qwen2.5-7B-Instruct)
│   ├── stage7_training_forecast_and_criteria.md # Dự báo & kết quả nghiệm thu thực đo Stage 7
│   └── stage8_evaluation_report.md      # Báo cáo đánh giá đa tầng Stage 8 (Base vs RAFT, 810 mẫu & phân tích lỗi)
├── src/
│   ├── common/                          # [SHARED] Tiện ích dùng chung (0 phụ thuộc ngược giữa 2 Pipeline)
│   │   ├── constants.py                 # BASE_DIR, LAW_CANONICAL_NAMES (1 nguồn duy nhất), UNACCENTED_FIXES
│   │   ├── io_utils.py                  # load_jsonl, write_jsonl (LF), load_env_file, setup_logging
│   │   └── text_utils.py                # canonical_law_name, fix_law_names_in_text, tokenize_vietnamese_legal
│   ├── corpus/                          # [PIPELINE I — STAGE 1 -> 3: CORPUS & KB]
│   │   ├── crawl.py                     # Stage 1: Thu thập & làm sạch văn bản luật (.docx)
│   │   ├── chunk.py                     # Stage 2: Regex Hierarchical Chunking (Phần->Chương->Mục->Điều->Khoản)
│   │   └── extract_schema.py            # Stage 3: Micro-batching Gemini Structured Outputs -> legal_kb.jsonl
│   ├── qa/                              # [PIPELINE I — STAGE 4: BASE QA & 100% COVERAGE]
│   │   ├── generate_qa.py               # Stage 4: Stratified Sampling, Multi-Style QA Gen & Group Split 90/10
│   │   └── curate_qa.py                 # Stage 4: Chuẩn hóa, Query Rewriting & phủ 100% Điều luật
│   ├── curation/                        # [PIPELINE I — STAGE 5: HUMAN-CENTRIC v2.1 & HF EXPORT]
│   │   ├── prepare_human_kit.py         # Stage 5: Chia 7 gói tình huống đa lĩnh vực (ẩn raw_text) & phiếu chấm tay
│   │   ├── generate_gforms_script.py    # Stage 5: Sinh Apps Script 1-Link Round-Robin Router (7 Google Forms)
│   │   ├── upgrade_dataset.py           # Stage 5: ViLexNorm Triage, Low-Overlap (<55%) & Multi-Hop QA
│   │   ├── humanize_dataset.py          # Stage 5: Paraphrase (Per-Article Guard) + ViLexNorm Noise (12% train)
│   │   ├── build_spot_check_ui.py       # Stage 5: Sinh giao diện HTML offline chấm tay 50 mẫu
│   │   ├── polish_answers.py            # Stage 5: Vá 4 lỗi hệ thống phần trả lời (Direct Answer Alignment)
│   │   └── export_hf_dataset.py         # Stage 5: Đóng gói v2.1 (4 splits + corpus) & đẩy Hugging Face Hub
│   ├── retrieval/                       # [PIPELINE II — STAGE 6: HYBRID RAG]
│   │   ├── text_utils.py                # Stage 6: build_index_text, SHA-256 checksum (re-export từ src.common)
│   │   ├── build_index.py               # Stage 6: Dựng Docstore + BM25 + FAISS IndexFlatIP (--from-embeddings)
│   │   └── retriever.py                 # Stage 6: Hybrid Retriever (RRF k=60) & --eval-v2-suite 4 lát cắt
│   ├── training/                        # [PIPELINE II — STAGE 7: RAFT PACKING & QLORA]
│   │   ├── prompt_templates.py          # Single Source of Truth cho System Prompt, Context Block & 5 mẫu Abstention IRAC
│   │   └── pack_raft.py                 # Đóng gói train_raft (5.929) & val_raft (314) với Union-Find Group Split & Hard Negatives
│   └── eval/                            # [PIPELINE II — STAGE 8: MULTI-TIER EVALUATION]
│       ├── prepare_eval_inputs.py       # Đóng gói 810 mẫu đánh giá (5 lát cắt) từ HybridRetriever + prompt_templates
│       └── evaluate.py                  # Chấm tự động 6 nhóm chỉ số Base vs RAFT & xuất stage8_evaluation_report.md
├── notebooks/
│   ├── encode_bge_m3_colab.ipynb        # Stage 6: Batch encode BAAI/bge-m3 trên GPU Colab Pro
│   ├── train_qwen_colab.ipynb           # Stage 7: QLoRA Fine-tuning Qwen2.5-7B-Instruct (Unsloth, Drive Checkpoint, Base vs RAFT)
│   └── eval_qwen_colab.ipynb            # Stage 8: Batch Inference đối chứng Base vs RAFT (BF16 gốc + PEFT LoRA)
├── app.py                               # Stage 8: Demo Web Gradio 2 cột (hiển thị rõ 11 bộ luật, IRAC + bảng Metadata)
├── luat_clean_docx/                     # 11 văn bản luật .docx đã chuẩn hóa
├── data/
│   ├── structured/
│   │   └── legal_kb.jsonl               # 5.501 bản ghi tri thức pháp lý có cấu trúc
│   ├── human_review/                    # 7 gói câu hỏi, Google Forms responses & kết quả chấm tay 50 mẫu
│   └── dataset/                         # Bộ dữ liệu chính thức v2.1 (6.997 mẫu)
│       ├── train.jsonl                  # 6.243 mẫu huấn luyện (gồm single-hop, multi-hop, human-style, ViLexNorm)
│       ├── test.jsonl                   # 687 mẫu kiểm thử sạch (0% leakage)
│       ├── test_real_queries.jsonl      # 26 câu hỏi đời thường từ 6 cộng tác viên (có question_raw & question)
│       ├── test_multihop.jsonl          # 41 câu hỏi đa điều luật (trích dẫn >= 2 Điều)
│       └── qa_stats.json                # Báo cáo kiểm định tự động
├── .env.example                         # Mẫu biến môi trường (GEMINI_API_KEY, HF_TOKEN, HF_AUTHOR_NAME...)
├── .gitignore
└── README.md
```

---

## 6. Hướng dẫn Cài đặt & Tái lập 2 Pipeline

### 6.1. Cài đặt môi trường
Yêu cầu Python 3.10+ và cấu hình API key từ [Google AI Studio](https://aistudio.google.com/apikey):

```powershell
pip install python-docx beautifulsoup4 pandas pyarrow requests pydantic google-genai python-dotenv rank-bm25 faiss-cpu huggingface_hub gradio
```

Tạo file `.env` từ file mẫu và điền thông tin cá nhân:
```powershell
Copy-Item .env.example .env
# Mở .env và điền GEMINI_API_KEY (và HF_TOKEN, HF_AUTHOR_NAME nếu xuất bản Hugging Face)
```

### 6.2. Chạy Pipeline I — Tạo & Chuẩn hóa Bộ dữ liệu (Stage 1 → 5)

```powershell
# Stage 1–3: Thu thập -> Chunking phân cấp -> Trích xuất Schema
python src/corpus/crawl.py
python src/corpus/chunk.py --strategy hybrid --max-dieu-chars 1200
python src/corpus/extract_schema.py --batch-size 6

# Stage 4: Sinh Q&A đa phong cách & phủ 100% Điều luật (2.614/2.614 Điều)
python src/qa/generate_qa.py --batch-size 4 --workers 2
python src/qa/curate_qa.py --fill-batch-size 6 --rewrite-batch-size 10 --workers 2

# Stage 5: Human-in-the-Loop (7 gói Google Forms), Low-Overlap, Multi-Hop, ViLexNorm & Answer Polishing
python src/curation/prepare_human_kit.py --split-by mixed --num-packs 7
python src/curation/generate_gforms_script.py
python src/curation/upgrade_dataset.py --phase all --workers 2
python src/curation/humanize_dataset.py --workers 2
python src/curation/build_spot_check_ui.py
python src/curation/polish_answers.py --workers 2

# Đóng gói chuẩn v2.1 & (tùy chọn) xuất bản lên Hugging Face Hub
python src/curation/export_hf_dataset.py
python src/curation/export_hf_dataset.py --push
```

### 6.3. Chạy Pipeline II — Hybrid Retrieval & Huấn luyện (Stage 6 → 8)

```powershell
# Stage 6: Dựng chỉ mục Hybrid Search & đánh giá trọn bộ 4 lát cắt v2.1 (sau khi chạy notebooks/encode_bge_m3_colab.ipynb trên Colab Pro)
python src/retrieval/build_index.py --from-embeddings data/index/kb_embeddings.npy
python src/retrieval/retriever.py --eval-v2-suite

# Stage 7: Đóng gói ngữ cảnh RAFT trên CPU -> Upload train_raft.jsonl & val_raft.jsonl lên Drive và chạy notebooks/train_qwen_colab.ipynb (Colab Pro L4/A100)
python src/training/pack_raft.py

# Stage 8: Đóng gói 810 mẫu đánh giá -> Chạy notebooks/eval_qwen_colab.ipynb trên Colab Pro -> Chấm điểm & chạy Demo Web Gradio
python src/eval/prepare_eval_inputs.py
python src/eval/evaluate.py
python app.py
```

---

## 7. Tài liệu Kỹ thuật Chi tiết
* [Thiết kế 2 Pipeline End-to-End (`docs/pipeline_design.md`)](./docs/pipeline_design.md)
* [Đặc tả Prompt & Schema Q&A (`docs/qa_prompt_spec.md`)](./docs/qa_prompt_spec.md)
* [Quy trình Tạo & Kiểm định Dữ liệu Q&A (`docs/qa_data_generation_guide.md`)](./docs/qa_data_generation_guide.md)
* [Báo cáo Kiểm định Stage 4 (`docs/phase4_qa_evaluation_report.md`)](./docs/phase4_qa_evaluation_report.md)
* [Báo cáo Tổng hợp Stage 5 — Chuẩn hóa Dataset v2.1 & Đánh giá Câu trả lời (`docs/stage5_human_centric_dataset_v2.md`)](./docs/stage5_human_centric_dataset_v2.md)
* [Kế hoạch Kỹ thuật Stage 7 — Đóng gói RAFT & QLoRA Fine-tuning (`docs/stage7_raft_qlora_plan.md`)](./docs/stage7_raft_qlora_plan.md)
* [Dự báo Thời gian Train & Tiêu chí Nghiệm thu Stage 7 (`docs/stage7_training_forecast_and_criteria.md`)](./docs/stage7_training_forecast_and_criteria.md)
* [Báo cáo Đánh giá Đa tầng Stage 8 — Base vs RAFT (`docs/stage8_evaluation_report.md`)](./docs/stage8_evaluation_report.md)

---

## 8. Tuyên bố Miễn trừ Trách nhiệm (Disclaimer)
Hệ thống và bộ dữ liệu được xây dựng phục vụ mục đích **nghiên cứu học thuật và phi thương mại** trong lĩnh vực Legal NLP / RAG. Các câu trả lời do mô hình tạo ra chỉ mang tính chất tham khảo, không thay thế tư vấn pháp lý chính thức của luật sư hoặc cơ quan nhà nước có thẩm quyền.
