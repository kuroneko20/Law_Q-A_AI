# Vietnam Legal AI — Hệ thống Trợ lý Pháp lý Việt Nam (Hybrid RAG + RAFT QLoRA)

[![Architecture](https://img.shields.io/badge/Architecture-2%20Pipelines%20%7C%20Data%20Engineering%20%2B%20RAG%20%26%20RAFT%20QLoRA-blue)](#2-kiến-trúc-2-pipeline-end-to-end)
[![Legal Corpus](https://img.shields.io/badge/Corpus-11%20Văn%20bản%20%7C%202.614%20Điều%20%7C%205.501%20Chunks-brightgreen)](#4-thống-kê-dữ-liệu--kiểm-định-chất-lượng)
[![QA Dataset v2.1](https://img.shields.io/badge/Dataset%20v2.1-6.997%20Samples%20%7C%20100%25%20Điều%20%7C%20Human--in--the--Loop-orange)](#4-thống-kê-dữ-liệu--kiểm-định-chất-lượng)
[![Dataset v3.0](https://img.shields.io/badge/Dataset%20v3.0-7.387%20Train%20%7C%201.108%20Test%20(9%20Splits)%20%7C%200%25%20Leakage-teal)](#46-nâng-cấp-dữ-liệu--kiểm-định-v30-v3-stage-1--v3-stage-3)
[![Hybrid Retrieval](https://img.shields.io/badge/Hybrid%20RRF%20v2.1-Chunk%20R%405%2095.92%25%20%7C%20Real%2084.62%25%20%7C%20Art%20R%405%2096.65%25-success)](#43-kết-quả-nghiệm-thu-stage-6--hybrid-retrieval-dataset-v21)
[![RAFT QLoRA](https://img.shields.io/badge/RAFT%20QLoRA-Qwen2.5--7B%20%7C%20eval__loss%200.2220-blueviolet)](#44-kết-quả-nghiệm-thu-stage-7--raft-qlora-fine-tuning-qwen25-7b-instruct)
[![Stage 8 Eval](https://img.shields.io/badge/Stage%208%20Eval-100%25%20IRAC%20%7C%20100%25%20Abstention%20%7C%20%2B15.2%25%20Numeric-brightgreen)](#45-kết-quả-đánh-giá-đa-tầng-stage-8--base-qwen25-7b-vs-raft-qlora)
[![v3 Ablation](https://img.shields.io/badge/v3%20Stage%204%20Ablation-Broad%2086.3%25%20%7C%20Yes%2FNo%20F1%2092.5%25%20%7C%20FalseRef%20--26.3%25-purple)](#47-kết-quả-ablation-study-3-chiều-v3-stage-4--base-vs-raft-v21-vs-raft-v30)

> **Tóm tắt:** Dự án được tổ chức thành **2 mạch tách bạch** phục vụ đối chứng nghiên cứu trên **máy cá nhân (CPU)** kết hợp **Google Colab Pro (GPU T4 / L4 / A100)**:
> - **Mạch Baseline Gốc `v2.1` (`Stage 1 → Stage 8`, đóng băng tại tag `v2.1-baseline`):**
>   - **Pipeline I (`Stage 1 → 5`):** Thu thập, phân đoạn cấu trúc pháp lý, trích xuất schema, sinh Q&A phủ 100% Điều luật, và chuẩn hóa Human-Centric (`Dataset v2.1`: `6.997` mẫu).
>   - **Pipeline II (`Stage 6 → 8`):** Hybrid Retrieval (`BAAI/bge-m3` FAISS + `BM25` + `RRF`), RAFT QLoRA (`Qwen2.5-7B-Instruct`), đánh giá đa tầng (`810` mẫu) và Demo Web `Gradio` (`app.py`).
> - **Mạch Upgrade Nghiên cứu `v3.0` (`v3 Stage 1 → v3 Stage 4`, tách riêng tại `src/v3_upgrade/`):** Nâng cấp thành **`Dataset v3.0` (`7.387` train + `1.108` test / 9 lát cắt, `0%` leakage)** với **Decision Tree Human-Likeness Verifier** (`86,23%` CV Acc), **`432/432` Điều khái quát chế tài**, **`826` tình huống diễn đàn & 6 vai diễn**, **`760` câu `v2.1` tinh lọc**, tái huấn luyện Calibrated RAFT `10%` trên L4 (`826 steps`, `eval_loss = 0.2476`) và **Ablation Study 3 chiều** (`Broad Sanction 86,26%`, `Yes/No F1 92,47%`, giảm `26,31%` False Refusal thực tế).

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

    subgraph P3["UPGRADE NGHIÊN CỨU v3.0 (TÁCH MẠCH VỚI BASELINE v2.1)"]
        direction LR
        V3A["v3 Stage 1 [ĐÃ XONG]<br/>Crawl HF 740 câu + Decision Tree v3.0<br/>CV Acc 86.23% | Sibling Expansion"] --> V3B["v3 Stage 2 & 3 [ĐÃ XONG]<br/>432 Broad Sanction + 357 Forum + 469 Persona<br/>+ 760 v2.1 Refined → train_v3 (7.387)"]
        V3B --> V3C["v3 Stage 4 [ĐÃ XONG]<br/>Encode 2.257 delta + RAFT 10% (6.600+787)<br/>L4 6h53m (eval_loss=0.2476)<br/>3-Way Ablation (1.108 mẫu, 9 lát cắt)"]
    end

    S3 --> S6
    S5 --> S7
    S5 --> S8
    S5 --> V3A
    S6 --> V3A
    S8 --> V3C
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

#### Mạch B — Bản Nâng cấp Nghiên cứu `v3.0` (`v3 Stage 1 → v3 Stage 4`)
| Giai đoạn `v3.0` | Module chính | Trạng thái | Kết quả thực tế |
| :--- | :--- | :---: | :--- |
| **`v3 Stage 1` — Crawl HF, Decision Tree & Sibling Expansion** | `src/v3_upgrade/{crawl_public_queries,human_likeness_verifier}.py`, `src/retrieval/retriever.py` | Hoàn thành | Kéo **740** câu công khai sạch (TVPL, Zalo, ALQAC); huấn luyện **Decision Tree `v3.0` (`n=501`)** đạt **5-Fold CV Acc `86,23%` / AUC `0,8887`**; thêm `expand_siblings=True` vào `HybridRetriever`. |
| **`v3 Stage 2` — Khái quát Chế tài & Triage Công khai/OOD** | `src/v3_upgrade/{generate_broad_sanctions,label_public_queries}.py` | Hoàn thành | Hoàn thành **432/432 Điều** `broad_sanction` (`386` train + `46` test, 100% IRAC & Numeric Grounding); triage `654/654` câu công khai → `52` scenario + `92` External OOD + `100` `test_abstention_v3`. |
| **`v3 Stage 3` — Mở rộng Tình huống, Tinh lọc `v2.1` & Hợp nhất `v3.0`** | `src/v3_upgrade/{mine_forum_scenarios,generate_persona_scenarios,refine_v21_mechanical_queries,merge_dataset_v3}.py` | Hoàn thành | Đào sâu **`357`** câu diễn đàn thật (`179k` TVPL) + sinh **`469`** tình huống 6 vai (`mean_p=0,9417`) + viết lại **`760`** câu máy móc `v2.1` (`p: 0,11→0,71`) → **`train_v3`: `7.387`** mẫu, **0% leakage**. |
| **`v3 Stage 4` — Calibrated RAFT (10%) & Ablation 3 chiều** | `merge_v3_embeddings.py`, `pack_raft.py --preset v3`, `evaluate.py`, `plot_ablation_v3.py`, 3 Colab Notebooks | Hoàn thành | Đóng gói `6.600` train + `787` val (`10%` Abstention), train QLoRA L4 (`826 steps / 6h53m`, `eval_loss = 0,2476`) & Ablation 1.108 mẫu: **`Broad Comp = 86,26%`**, **`Yes/No F1 = 92,47%`**, giảm **`-26,31%` False Refusal**. |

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

> **Ghi nhận trung thực chuyển sang Stage 8** *(chi tiết tại [`docs/reports/v21/stage7_training_report.md`](./docs/reports/v21/stage7_training_report.md))* :
> 1. Cả Base lẫn RAFT đều xuất hiện lỗi vỡ chữ số năm (`2024 → 224 / 2022 / 2224`) ở 2/4 ca khi suy luận qua **4-bit NF4 + Unsloth fast inference** → **đã được xác minh & xóa sổ hoàn toàn (`0 / 810`) ở Stage 8** khi suy luận bằng **`Qwen2.5-7B-Instruct` bản `bfloat16` gốc + LoRA PEFT**.
> 2. Ở ca Multi-Hop, model trả lời đúng mức phạt `10–20 triệu` nhưng mới trích dẫn `1/2` Điều → đã đo định lượng đầy đủ *Full-Citation* vs *Partial-Citation* trên 41 câu `test_multihop.jsonl` ở Stage 8.

### 4.5. Kết quả Đánh giá Đa tầng Stage 8 — `Base Qwen2.5-7B` vs `RAFT QLoRA` (`n = 810` mẫu)

Suy luận đối chứng trên **`Qwen/Qwen2.5-7B-Instruct` (`bfloat16` gốc) + PEFT LoRA** qua [`notebooks/eval_qwen_colab.ipynb`](./notebooks/eval_qwen_colab.ipynb) và chấm tự động bằng [`src/eval/evaluate.py`](./src/eval/evaluate.py) (chi tiết đầy đủ tại [`docs/reports/v21/stage8_evaluation_report.md`](./docs/reports/v21/stage8_evaluation_report.md)):

| Chỉ số định lượng trọng tâm | **Base Qwen2.5-7B** | **RAFT QLoRA** | Delta (`RAFT − Base`) | Ghi chú trung thực |
| :--- | :---: | :---: | :---: | :--- |
| **IRAC 3-Part Compliance (`810` mẫu)** | `99,42%` *(OOS `70%`)* | **`100,00%`** | `+0,58%` | Khớp chuẩn 3 phần trên mọi lát cắt. |
| **Clean Output & Year-Glitch (`810` mẫu)** | `99,85%` (`1` CJK) | **`100,00%` (`0` lỗi)** | `+0,15%` | Xóa sổ 100% lỗi vỡ số năm từ 4-bit Unsloth. |
| **True Abstention (`test_abstention`, n=30)** | `50,00%` (`15/30`) | **`100,00%` (`30/30`)** | **`+50,00%`** | Không bịa đặt luật ngoài 11 bộ luật; từ chối thêm `30,23%` ca Retrieval Miss (Base `0%`). |
| **Yes/No Macro-F1 / Acc (`test` full-hit, n=274)** | `79,46%` / `75,18%` | **`89,47%` / `86,13%`** | **`+10,01%` / `+10,95%`** | Đạt chuẩn mục tiêu ALQAC Task 2 (`test_multihop` E2E cũng tăng `+19,46%` F1). |
| **Numeric Factuality (`test` full-hit, n=132)** | `70,45%` | **`85,61%`** | **`+15,16%`** | Vượt trội Base về độ chính xác tiền phạt & án tù. |
| **Exact Statute+Year (`test` full-hit, n=659)** | `91,35%` | **`89,38%`** | `-1,97%` | Chênh nhẹ do `5,31%` False Refusal (trên các ca trả lời đạt `94,4%`). |
| **False Refusal (`test` / `test_real` full-hit)** | `0,61%` / `0,00%` | `5,31%` / **`40,00%`** | `+4,70%` / `+40,00%` | **Trade-off ghi nhận rõ:** `16%` Abstention khiến model quá thận trọng trên câu khẩu ngữ ngắn (`test_real`) → định hướng tinh chỉnh xuống `8–10%` ở v2.2. |

### 4.6. Nâng cấp Dữ liệu & Kiểm định `v3.0` (`v3 Stage 1 → v3 Stage 3`)

Để khắc phục 3 điểm yếu thực đo của Stage 8 (`40%` Over-Refusal, thiếu câu hỏi khái quát chế tài toàn Điều và quy mô `test_real` còn nhỏ), bộ dữ liệu được nâng cấp lên **`Dataset v3.0`** (`data/dataset/v3/`) có kiểm chứng định lượng qua **Decision Tree `v3.0`** (`n = 501`, 5-Fold CV **Accuracy = `86,23%`**, **Precision = `82,67%`**, **ROC-AUC = `0,8887`**):

| Chỉ số Kiểm định Dữ liệu | Baseline Gốc (`v2.1`) | Baseline Update (`v3.0`) | Cải thiện |
| :--- | :---: | :---: | :---: |
| **Quy mô tập Train (`train` vs `train_v3`)** | `6.243` | **`7.387`** (`2.348` Điều) | `+1.144` mẫu (+18,3%) |
| **Độ giống người (`mean_p_human` — Decision Tree `v3.0`)** | `0,3564` | **`0,4635`** | **`+30,1%`** *(tương đối)* |
| **Câu hỏi lộ số Điều/Nghị định (`has_statute_ref >= 1`)** | `131` (`2,10%`) | **`17` (`0,23%`)** | **Giảm 87%** |
| **Câu chép văn bản cao (`overlap >= 0,85`)** | `947` (`15,17%`) | **`515` (`6,97%`)** | **Giảm 54%** |
| **Phủ câu hỏi khái quát toàn Điều (`broad_sanction`)** | `0` | **`432 / 432` Điều** (`386` train + `46` test) | **100% Điều chế tài** |
| **Tình huống thật & Kể chuyện 6 vai (`train`)** | `31` câu thật | **`787` mẫu mới** (`46+321` diễn đàn thật + `420` 6 vai) | **Tăng ~25x** |
| **Bộ Test Ablation (0% leakage nội bộ)** | `5` lát cắt (`810` mẫu) | **`9` lát cắt (`1.108` mẫu)** *(gồm `92` OOD & `100` Abstention)* | Mở rộng đánh giá OOD & Over-Refusal |

![Cây quyết định kiểm định giọng con người v3.0](./docs/assets/human_verifier_decision_tree.png)
![Tầm quan trọng các đặc trưng Decision Tree v3.0](./docs/assets/human_verifier_feature_importance.png)

### 4.7. Kết quả Ablation Study 3 chiều (`v3 Stage 4`) — `Base` vs `RAFT v2.1` vs `RAFT v3.0` (`n = 1.108` mẫu)

Huấn luyện QLoRA `RAFT v3.0` (`6.600` train + `787` val, `10%` Abstention) trên Colab Pro L4 hoàn tất **`826` steps (`2.0` epochs)** trong **`6 giờ 53 phút 01 giây`**, `eval_loss` giảm đơn điệu từ **`0,2971 → 0,2476`** (`0%` overfit). Đối chứng 3 chiều trên **1.108 mẫu / 9 lát cắt** (chi tiết & phân tích 133 ca lỗi xem tại [`docs/reports/v3/v3_ablation_report.md`](./docs/reports/v3/v3_ablation_report.md)):

| Chỉ số trọng tâm | **Base Qwen2.5-7B** | **RAFT v2.1** | **RAFT v3.0** | Delta (`v3 − v2.1`) | Delta (`v3 − Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **IRAC 3-Part & Clean Output (`test`, n=687)** | `99,42%` / `99,85%` | `100,00%` / `100,00%` | **`100,00%` / `100,00%`** | `0,00%` | `+0,58%` / `+0,15%` |
| **Yes/No Macro-F1 (`test` full-hit)** | `81,60%` | `89,47%` | **`92,47%`** | **`+3,00%`** | **`+10,87%`** |
| **Exact Statute+Year (`test` full-hit)** | `91,35%` | `89,38%` | **`92,26%`** | **`+2,88%`** | `+0,91%` |
| **Numeric Factuality (`test` full-hit, n=132)** | `70,45%` | **`85,61%`** | `84,85%` | `-0,76%` | **`+14,40%`** |
| **Broad Sanction Completeness (`test_broad_sanction` full-hit, n=46)** | `60,20%` | `57,83%` | **`86,26%`** | **`+28,43%`** | **`+26,06%`** |
| **False Refusal ↓ (`test_real_v3_combined` full-hit, n=67)** | `0,00%` | `45,61%` | **`19,30%`** | **`-26,31%`** | `+19,30%` |
| **Yes/No Acc / Broad Comp (`test_persona_scenario`, n=49)** | `73,68%` / `87,34%` | `78,95%` / `67,34%` | **`89,47%` / `91,27%`** | **`+10,52%` / `+23,93%`** | **`+15,79%` / `+3,93%`** |
| **True Abstention ↑ (`test_abstention_v3`, n=100)** | `36,00%` | **`98,00%`** | **`94,00%`** | `-4,00%` | **`+58,00%`** |
| **External OOD Exact Cite / Numeric (`test_ood_external` hit, n=92)** | `90,00%` / `77,78%` | `83,33%` / `83,33%` | **`88,89%` / `88,89%`** | **`+5,56%` / `+5,56%`** | `-1,11%` / **`+11,11%`** |

![Biểu đồ Ablation Study v3.0](./docs/assets/v3_ablation_main_metrics.png)
![Đánh đổi An toàn vs Từ chối nhầm v3.0](./docs/assets/v3_overrefusal_vs_abstention.png)
![So sánh External OOD và Eval Loss v2.1 vs v3.0](./docs/assets/v3_ood_and_loss_comparison.png)

---

## 5. Cấu trúc Thư mục Dự án

```text
project/
├── docs/
│   ├── assets/
│   │   ├── stage7_loss_curve.png        # Đồ thị Train Loss vs Eval Loss thực đo Stage 7 (L4, 742 steps)
│   │   ├── human_verifier_decision_tree.png # Cây quyết định kiểm định giọng con người v3.0 (CV Acc 86.23%)
│   │   ├── human_verifier_feature_importance.png # Biểu đồ tầm quan trọng 8 đặc trưng của Verifier v3.0
│   │   ├── v3_ablation_main_metrics.png # Biểu đồ Ablation 3 chiều các chỉ số chính (300 DPI)
│   │   ├── v3_overrefusal_vs_abstention.png # Đánh đổi True Abstention vs False Refusal (300 DPI)
│   │   ├── v3_ood_and_loss_comparison.png # External OOD & Eval Loss Curve v2.1 vs v3.0 (300 DPI)
│   │   └── v3_loss_curve.png            # Đồ thị Train Loss vs Eval Loss thực đo RAFT v3.0 (L4, 826 steps)
│   ├── specs/                           # Đặc tả kỹ thuật & thiết kế
│   │   ├── qa_prompt_spec.md            # Đặc tả Prompt, Taxonomy & Schema Q&A (Stage 4)
│   │   ├── qa_data_generation_guide.md  # Quy trình sinh, hậu kiểm & chia tập Q&A (Stage 4)
│   │   └── stage7_raft_qlora_plan.md    # Kế hoạch kỹ thuật Stage 7 (RAFT Packing & QLoRA)
│   ├── reports/
│   │   ├── v21/                         # Báo cáo nghiệm thu Baseline Gốc v2.1 (Stage 4 -> 8)
│   │   │   ├── stage4_qa_evaluation.md
│   │   │   ├── stage5_human_centric_dataset.md
│   │   │   ├── stage7_training_report.md
│   │   │   └── stage8_evaluation_report.md
│   │   └── v3/                          # Báo cáo nghiệm thu Upgrade v3.0 (v3 Stage 1 -> 4)
│   │       └── v3_ablation_report.md
│   ├── pipeline_design.md               # Kiến trúc tổng (Baseline v2.1: Stage 1->8 | Upgrade v3.0: v3 Stage 1->4)
│   └── v3_research_plan_and_baseline.md # Đối chứng Baseline Gốc v2.1 vs Update v3.0
├── src/
│   ├── common/                          # [SHARED] Tiện ích dùng chung (0 phụ thuộc ngược giữa các Pipeline)
│   │   ├── constants.py                 # BASE_DIR, LAW_CANONICAL_NAMES (1 nguồn duy nhất), UNACCENTED_FIXES
│   │   ├── io_utils.py                  # load_jsonl, write_jsonl (LF), load_env_file, setup_logging
│   │   └── text_utils.py                # canonical_law_name, fix_law_names_in_text, tokenize_vietnamese_legal
│   ├── corpus/                          # [BASELINE v2.1 — STAGE 1 -> 3: CORPUS & KB]
│   │   ├── crawl.py                     # Stage 1: Thu thập & làm sạch văn bản luật (.docx)
│   │   ├── chunk.py                     # Stage 2: Regex Hierarchical Chunking (Phần->Chương->Mục->Điều->Khoản)
│   │   └── extract_schema.py            # Stage 3: Micro-batching Gemini Structured Outputs -> legal_kb.jsonl
│   ├── qa/                              # [BASELINE v2.1 — STAGE 4: BASE QA & 100% COVERAGE]
│   │   ├── generate_qa.py               # Stage 4: Stratified Sampling, Multi-Style QA Gen & Group Split 90/10
│   │   └── curate_qa.py                 # Stage 4: Chuẩn hóa, Query Rewriting & phủ 100% Điều luật
│   ├── curation/                        # [BASELINE v2.1 — STAGE 5: HUMAN-CENTRIC v2.1 & HF EXPORT]
│   │   ├── prepare_human_kit.py         # Stage 5: Chia 7 gói tình huống đa lĩnh vực (ẩn raw_text) & phiếu chấm tay
│   │   ├── generate_gforms_script.py    # Stage 5: Sinh Apps Script 1-Link Round-Robin Router (7 Google Forms)
│   │   ├── upgrade_dataset.py           # Stage 5: ViLexNorm Triage, Low-Overlap (<55%) & Multi-Hop QA
│   │   ├── humanize_dataset.py          # Stage 5: Paraphrase (Per-Article Guard) + ViLexNorm Noise (12% train)
│   │   ├── build_spot_check_ui.py       # Stage 5: Sinh giao diện HTML offline chấm tay 50 mẫu
│   │   ├── polish_answers.py            # Stage 5: Vá 4 lỗi hệ thống phần trả lời (Direct Answer Alignment)
│   │   └── export_hf_dataset.py         # Stage 5: Đóng gói v2.1 (4 splits + corpus) & đẩy Hugging Face Hub
│   ├── v3_upgrade/                      # [UPGRADE v3.0 — v3 STAGE 1 -> 3: DATA UPGRADE & VERIFIER]
│   │   ├── crawl_public_queries.py      # v3 Stage 1: Crawl & lọc PII/NFC từ HF (TVPL, Zalo, ALQAC)
│   │   ├── human_likeness_verifier.py   # v3 Stage 1: Decision Tree 8 features + Gemini Critic Agent
│   │   ├── generate_broad_sanctions.py  # v3 Stage 2: Sinh câu hỏi khái quát chế tài 432/432 Điều
│   │   ├── label_public_queries.py      # v3 Stage 2: Triage & tái sinh IRAC 2024-2025 cho câu công khai/OOD
│   │   ├── mine_forum_scenarios.py      # v3 Stage 3: Đào sâu tình huống từ 179.458 câu tuvanphapluat
│   │   ├── generate_persona_scenarios.py # v3 Stage 3: Sinh tình huống kể chuyện theo 6 vai diễn (2023-2025)
│   │   ├── refine_v21_mechanical_queries.py # v3 Stage 3: Tinh lọc & viết lại 760 câu máy móc/lộ luật trong v2.1
│   │   ├── merge_dataset_v3.py          # v3 Stage 3: Hợp nhất Dataset v3.0 (0% leakage) & delta encode list
│   │   └── export_hf_dataset_v3.py      # v3 Stage 3: Đóng gói & đẩy Hugging Face (configs: qa_v3, qa, corpus)
│   ├── retrieval/                       # [HYBRID RAG — STAGE 6 & v3 STAGE 4]
│   │   ├── text_utils.py                # Stage 6: build_index_text, SHA-256 checksum (re-export từ src.common)
│   │   ├── build_index.py               # Stage 6: Dựng Docstore + BM25 + FAISS IndexFlatIP (--from-embeddings)
│   │   ├── merge_v3_embeddings.py       # v3 Stage 4: Ghép & căn chỉnh embedding delta v3.0 với v2.1
│   │   └── retriever.py                 # Stage 6 & v3: Hybrid Retriever (RRF k=60, Sibling Expansion)
│   ├── training/                        # [RAFT PACKING — STAGE 7 & v3 STAGE 4]
│   │   ├── prompt_templates.py          # Single Source of Truth cho System Prompt, Context Block & 5 mẫu Abstention IRAC
│   │   └── pack_raft.py                 # Đóng gói RAFT v2.1 (16% Abstention) & --preset v3 (10% Calibrated)
│   └── eval/                            # [EVALUATION — STAGE 8 & v3 STAGE 4]
│       ├── prepare_eval_inputs.py       # Đóng gói 810 mẫu (v2.1) hoặc 1.108 mẫu (--suite v3)
│       ├── evaluate.py                  # Chấm tự động Base vs v2.1 vs v3.0 + Broad Sanction Completeness
│       └── plot_ablation_v3.py          # v3 Stage 4: Vẽ 3 biểu đồ Ablation Study 300 DPI vào docs/assets/
├── notebooks/
│   ├── encode_bge_m3_colab.ipynb        # Stage 6 / v3 Stage 4: Batch encode BAAI/bge-m3 (ENCODE_V3_DELTA)
│   ├── train_qwen_colab.ipynb           # Stage 7 / v3 Stage 4: QLoRA Fine-tuning (RUN_VERSION='v3', group_by_length)
│   ├── eval_qwen_colab.ipynb            # Stage 8 / v3 Stage 4: Batch Inference BF16 gốc (v3_ablation)
│   └── serve_qwen_colab.ipynb           # Stage 8B: Serve Qwen2.5-7B RAFT LoRA qua FastAPI + Cloudflare Tunnel
├── app.py                               # Stage 8: Demo Web Gradio 2 cột (hiển thị rõ 11 bộ luật, IRAC + bảng Metadata)
├── luat_clean_docx/                     # 11 văn bản luật .docx đã chuẩn hóa
├── data/
│   ├── structured/
│   │   └── legal_kb.jsonl               # 5.501 bản ghi tri thức pháp lý có cấu trúc
│   ├── human_review/                    # 7 gói câu hỏi, Google Forms responses & kết quả chấm tay 50 mẫu
│   └── dataset/                         # Bộ dữ liệu chính thức v2.1 (6.997 mẫu) & v3.0
│       ├── train.jsonl                  # 6.243 mẫu huấn luyện (v2.1 đóng băng)
│       ├── test.jsonl                   # 687 mẫu kiểm thử sạch (0% leakage)
│       ├── test_real_queries.jsonl      # 26 câu hỏi đời thường từ 6 cộng tác viên (có question_raw & question)
│       ├── test_multihop.jsonl          # 41 câu hỏi đa điều luật (trích dẫn >= 2 Điều)
│       ├── qa_stats.json                # Báo cáo kiểm định tự động v2.1
│       └── v3/                          # Bộ dữ liệu nâng cấp v3.0 (7.387 train + 1.108 test / 9 lát cắt)
├── .env.example                         # Mẫu biến môi trường (GEMINI_API_KEY, HF_TOKEN, HF_AUTHOR_NAME...)
├── .gitignore
└── README.md
```

---

## 6. Hướng dẫn Cài đặt & Tái lập 2 Pipeline

### 6.1. Cài đặt môi trường
Yêu cầu Python 3.10+ và cấu hình API key từ [Google AI Studio](https://aistudio.google.com/apikey):

```powershell
pip install python-docx beautifulsoup4 pandas pyarrow requests pydantic google-genai python-dotenv rank-bm25 faiss-cpu huggingface_hub gradio scikit-learn matplotlib datasets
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

### 6.4. Chạy Nâng cấp Nghiên cứu `v3.0` (`v3 Stage 1 → v3 Stage 4`)

```powershell
# v3 Stage 1–3: Thu thập công khai, Decision Tree v3.0, Broad Sanctions (432), Tình huống (Forum + Persona), Tinh lọc v2.1 & Hợp nhất
python src/v3_upgrade/crawl_public_queries.py
python src/v3_upgrade/human_likeness_verifier.py
python src/v3_upgrade/generate_broad_sanctions.py --workers 2
python src/v3_upgrade/label_public_queries.py --workers 2
python src/v3_upgrade/mine_forum_scenarios.py --batch-size 4 --workers 2
python src/v3_upgrade/generate_persona_scenarios.py --batch-size 3 --workers 2
python src/v3_upgrade/refine_v21_mechanical_queries.py --batch-size 10 --workers 2
python src/v3_upgrade/merge_dataset_v3.py

# Đóng gói chuẩn Hugging Face v3.0 (cùng v2.1 & corpus) & đẩy lên Hugging Face Hub
python src/v3_upgrade/export_hf_dataset_v3.py
python src/v3_upgrade/export_hf_dataset_v3.py --push

# v3 Stage 4: Encode 2.257 câu delta trên Colab (encode_bge_m3_colab.ipynb) -> Đóng gói RAFT 10% & Eval v3 trên CPU
python src/retrieval/merge_v3_embeddings.py
python src/training/pack_raft.py --preset v3
python src/eval/prepare_eval_inputs.py --suite v3

# Sau khi chạy train_qwen_colab.ipynb (v3) & eval_qwen_colab.ipynb (v3_ablation) trên Colab L4 -> Chấm Ablation 3 chiều & vẽ 3 biểu đồ 300 DPI
python src/eval/evaluate.py --inputs data/eval/eval_inputs_v3.jsonl --base-preds data/eval/eval_preds_base_full.jsonl --raft-preds data/eval/eval_preds_raft_v21_full.jsonl --raft-v3-preds data/eval/eval_preds_raft_v3.jsonl --report-json data/eval/stage9_v3_ablation_report.json --error-jsonl data/eval/stage9_error_analysis.jsonl --report-md docs/reports/v3/v3_ablation_report.md
python src/eval/plot_ablation_v3.py
```

---

## 7. Tài liệu Kỹ thuật Chi tiết
* [Thiết kế Kiến trúc Tổng thể (`docs/pipeline_design.md`)](./docs/pipeline_design.md)
* [Kế hoạch & Đối chứng Baseline Gốc `v2.1` vs Update `v3.0` (`docs/v3_research_plan_and_baseline.md`)](./docs/v3_research_plan_and_baseline.md)
* [Đặc tả Prompt & Schema Q&A (`docs/specs/qa_prompt_spec.md`)](./docs/specs/qa_prompt_spec.md)
* [Quy trình Tạo & Kiểm định Dữ liệu Q&A (`docs/specs/qa_data_generation_guide.md`)](./docs/specs/qa_data_generation_guide.md)
* [Kế hoạch Kỹ thuật Stage 7 — Đóng gói RAFT & QLoRA (`docs/specs/stage7_raft_qlora_plan.md`)](./docs/specs/stage7_raft_qlora_plan.md)
* [Báo cáo Kiểm định Stage 4 (`docs/reports/v21/stage4_qa_evaluation.md`)](./docs/reports/v21/stage4_qa_evaluation.md)
* [Báo cáo Tổng hợp Stage 5 — Chuẩn hóa Dataset v2.1 (`docs/reports/v21/stage5_human_centric_dataset.md`)](./docs/reports/v21/stage5_human_centric_dataset.md)
* [Báo cáo Dự báo & Nghiệm thu Train Stage 7 (`docs/reports/v21/stage7_training_report.md`)](./docs/reports/v21/stage7_training_report.md)
* [Báo cáo Đánh giá Đa tầng Stage 8 — Base vs RAFT (`docs/reports/v21/stage8_evaluation_report.md`)](./docs/reports/v21/stage8_evaluation_report.md)
* [Báo cáo Ablation Study 3 chiều `v3 Stage 4` — Base vs v2.1 vs v3.0 (`docs/reports/v3/v3_ablation_report.md`)](./docs/reports/v3/v3_ablation_report.md)

---

## 8. Tuyên bố Miễn trừ Trách nhiệm (Disclaimer)
Hệ thống và bộ dữ liệu được xây dựng phục vụ mục đích **nghiên cứu học thuật và phi thương mại** trong lĩnh vực Legal NLP / RAG. Các câu trả lời do mô hình tạo ra chỉ mang tính chất tham khảo, không thay thế tư vấn pháp lý chính thức của luật sư hoặc cơ quan nhà nước có thẩm quyền.
