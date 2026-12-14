"""
Chặng 1 (Phase 4.6): Chuẩn bị Gói Dữ liệu Đọc & Chấm tay cho Tác giả (Human-in-the-Loop Kit).

Tham chiếu thiết kế: `docs/reports/v21/stage5_human_centric_dataset.md`
Chạy 100% trên CPU máy cá nhân (0 tốn API), sinh bộ file làm việc tại `data/human_review/`:
  1. `reading_guide_for_queries.md`  : Tài liệu đọc tóm tắt 60 tình huống (40 đơn + 20 cặp đa điều luật),
                                       CỐ TÌNH ẨN `raw_text` hàn lâm để tác giả đặt câu hỏi tự nhiên (low lexical overlap).
  2. `my_real_queries_template.csv`  : Bảng điền câu hỏi thật của tác giả (UTF-8-SIG mở trực tiếp bằng Excel / VS Code),
                                       tách bạch `train_seed` và `test_benchmark` đảm bảo 0% Data Leakage.
  3. `spot_check_50.csv`             : 50 mẫu phân tầng từ `test.jsonl` kèm `raw_text` gốc để chấm tay `PASS` / `FAIL`.
  4. `abstention_template.csv`       : Khung 30 câu hỏi ngoài phạm vi 11 bộ luật để đo `Abstention Rate` ở GĐ 7.
  5. `vague_self_ref_audit.json`     : Danh sách các mẫu còn dính từ tự quy chiếu mờ (`tội này`, `quy định này`...) để dọn ở Chặng 2.

Cách chạy:
    python src/curation/prepare_human_kit.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import logging
from pathlib import Path
import random
import re
from typing import Optional

import numpy as np

try:
    from src.common import canonical_law_name, load_jsonl
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.common import canonical_law_name, load_jsonl  # type: ignore[no-redef]

BASE_DIR = Path(__file__).resolve().parents[2]
KB_PATH = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DATASET_DIR = BASE_DIR / "data" / "dataset"
INDEX_DIR = BASE_DIR / "data" / "index"
DEFAULT_OUT_DIR = BASE_DIR / "data" / "human_review"

DOMAIN_LABELS: dict[str, str] = {
    "giao_thong": "Giao thông đường bộ",
    "hinh_su_dan_su": "Hình sự & Dân sự",
    "kinh_te": "Kinh tế – Doanh nghiệp – Đầu tư",
    "y_te": "Y tế – Khám chữa bệnh",
}

BOILERPLATE_SUMMARY_RE = re.compile(
    r"(phạm vi điều chỉnh|đối tượng áp dụng|giải thích từ ngữ|hiệu lực thi hành|"
    r"trách nhiệm thi hành|điều khoản chuyển tiếp|tổ chức thực hiện)",
    re.IGNORECASE,
)

VAGUE_SELF_REF_RE = re.compile(
    r"\b(tội này|hành vi này|trường hợp này|mức phạt này|quy định này|vụ án này|đối tượng này|"
    r"nghị định này|luật này|bộ luật này|điều này|khoản này|văn bản này)\b",
    re.IGNORECASE,
)

OUT_OF_SCOPE_TOPICS: tuple[tuple[str, str, str], ...] = (
    (
        "Lao động & Tiền lương (Bộ luật Lao động 2019)",
        "Quy định nghỉ phép năm, làm thêm giờ OT, sa thải trái luật, thử việc, nợ lương",
        "Ví dụ hướng hỏi: thử việc tối đa bao lâu / nghỉ việc báo trước mấy ngày...",
    ),
    (
        "Đất đai & Sổ đỏ (Luật Đất đai 2024)",
        "Cấp sổ đỏ đất không giấy tờ, tách thửa, đền bù thu hồi đất, tranh chấp lối đi",
        "Ví dụ hướng hỏi: đất nông nghiệp có lên thổ cư được không...",
    ),
    (
        "Hôn nhân & Gia đình (Luật Hôn nhân và Gia đình 2014)",
        "Chia tài sản khi ly hôn, giành quyền nuôi con dưới 36 tháng, cấp dưỡng, kết hôn",
        "Ví dụ hướng hỏi: ly hôn đơn phương tài sản trước hôn nhân chia sao...",
    ),
    (
        "Thuế TNCN & Hộ kinh doanh (Luật Thuế TNCN / Quản lý thuế)",
        "Giảm trừ gia cảnh, hoàn thuế thu nhập cá nhân, đóng thuế bán hàng online",
        "Ví dụ hướng hỏi: lương bao nhiêu thì phải đóng thuế thu nhập cá nhân...",
    ),
    (
        "Cư trú & Căn cước (Luật Cư trú / Luật Căn cước 2023)",
        "Đăng ký tạm trú ở nhà thuê, làm thẻ căn cước cho trẻ dưới 14 tuổi, xóa thường trú",
        "Ví dụ hướng hỏi: thuê trọ không đăng ký tạm trú phạt bao nhiêu...",
    ),
    (
        "Bảo hiểm xã hội & Thai sản (Luật Bảo hiểm xã hội 2024)",
        "Rút BHXH 1 lần, điều kiện hưởng chế độ thai sản cho chồng/vợ, trợ cấp thất nghiệp",
        "Ví dụ hướng hỏi: đóng bảo hiểm mấy tháng thì được hưởng thai sản...",
    ),
)


def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("prepare_human_kit")


def format_penalty_brief(rec: dict) -> str:
    parts: list[str] = []
    if rec.get("fine_range"):
        parts.append(f"Phạt tiền: {rec['fine_range']}")
    if rec.get("prison_range"):
        parts.append(f"Phạt tù: {rec['prison_range']}")
    if rec.get("additional_penalty"):
        parts.append(f"Bổ sung/Khắc phục: {rec['additional_penalty']}")
    return " | ".join(parts) if parts else "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"


def is_practical_chunk(rec: dict) -> bool:
    """Ưu tiên các điều khoản giàu tình huống thực tế cho người dân đọc và đặt câu hỏi."""
    summary = str(rec.get("action_summary") or "").strip()
    raw = str(rec.get("raw_text") or "").strip()
    if len(summary) < 35 or len(raw) < 110:
        return False
    if BOILERPLATE_SUMMARY_RE.search(summary[:80]) or BOILERPLATE_SUMMARY_RE.search(raw.splitlines()[0]):
        return False
    return True


def select_single_hop_topics(
    kb_rows: list[dict],
    train_articles: set[tuple[str, str]],
    test_articles: set[tuple[str, str]],
    *,
    per_split_count: int = 20,
    seed: int = 42,
) -> list[dict]:
    """
    Chọn `per_split_count` chủ đề đơn từ tập `test_articles` (làm `test_benchmark`)
    và `per_split_count` chủ đề đơn từ tập `train_articles` (làm `train_seed`),
    phân đều trên 4 lĩnh vực và không trùng Điều luật.
    """
    rng = random.Random(seed)
    domains = sorted(DOMAIN_LABELS.keys())
    quota_per_domain = per_split_count // len(domains)

    selected_topics: list[dict] = []
    used_articles: set[tuple[str, str]] = set()

    for split_origin, allowed_articles in (
        ("test_benchmark", test_articles),
        ("train_seed", train_articles),
    ):
        by_domain: dict[str, list[dict]] = defaultdict(list)
        for r in kb_rows:
            art_key = (str(r.get("so_hieu") or ""), str(r.get("dieu_so") or ""))
            if art_key not in allowed_articles or not is_practical_chunk(r):
                continue
            by_domain[str(r.get("linh_vuc") or "")].append(r)

        split_picks: list[dict] = []
        for dom in domains:
            pool = list(by_domain.get(dom, []))
            rng.shuffle(pool)
            # Ưu tiên có chế tài ~60% và quy định quyền/nghĩa vụ ~40% cho đa dạng
            pen_pool = [r for r in pool if r.get("has_penalty") or r.get("fine_range") or r.get("prison_range")]
            non_pen_pool = [r for r in pool if r not in pen_pool]
            ordered = []
            for a, b in zip(pen_pool, non_pen_pool):
                ordered.extend([a, b])
            ordered.extend(pen_pool[len(non_pen_pool) :])
            ordered.extend(non_pen_pool[len(pen_pool) :])

            dom_count = 0
            for r in ordered:
                art_key = (str(r["so_hieu"]), str(r["dieu_so"]))
                if art_key in used_articles:
                    continue
                used_articles.add(art_key)
                split_picks.append(r)
                dom_count += 1
                if dom_count >= quota_per_domain:
                    break

        for r in split_picks:
            law_vi = canonical_law_name(r["so_hieu"], r.get("law_name", ""))
            selected_topics.append(
                {
                    "split_origin": split_origin,
                    "hop_type": "single_hop",
                    "linh_vuc": r["linh_vuc"],
                    "chunk_ids": [r["chunk_id"]],
                    "law_and_articles": f"{r['article_number']} — {law_vi}",
                    "situation_summary": r["action_summary"],
                    "penalty_info": format_penalty_brief(r),
                    "keywords_hint": ", ".join((r.get("keywords") or [])[:5]),
                }
            )

    return selected_topics


def select_multi_hop_topics(
    kb_rows: list[dict],
    kb_embeddings: Optional[np.ndarray],
    train_articles: set[tuple[str, str]],
    test_articles: set[tuple[str, str]],
    *,
    total_pairs: int = 20,
) -> list[dict]:
    """
    Sử dụng ma trận vector `BAAI/bge-m3` từ GĐ 5 để tìm 20 cặp điều luật liên kết chéo thực chất
    (Luật <-> Nghị định, Hành chính <-> Hình sự, Dân sự <-> Thương mại/Doanh nghiệp, Y tế).
    Đảm bảo 0% Data Leakage: cả 2 chunk trong 1 cặp BẮT BUỘC thuộc cùng `train_articles` hoặc cùng `test_articles`.
    """
    if kb_embeddings is None or len(kb_embeddings) != len(kb_rows):
        raise RuntimeError(
            "Can co `data/index/kb_embeddings.npy` khop voi `legal_kb.jsonl` (tu GD 5) de ghep cap Multi-Hop chinh xac."
        )

    def get_split(rec: dict) -> Optional[str]:
        key = (str(rec.get("so_hieu") or ""), str(rec.get("dieu_so") or ""))
        if key in test_articles:
            return "test_benchmark"
        if key in train_articles:
            return "train_seed"
        return None

    # 4 nhóm liên kết chéo pháp lý thực tế: (law_a, law_b, domain_label, target_count, min_sim, max_sim)
    # Yêu cầu min_sim >= 0.72 để đảm bảo 2 điều luật thực sự bổ trợ cùng 1 tình huống pháp lý
    pair_recipes = [
        ("36/2024/QH15", "168/2024/NĐ-CP", "giao_thong", 7, 0.72, 0.92),
        ("168/2024/NĐ-CP", "100/2015/QH13", "giao_thong", 4, 0.70, 0.92),
        ("91/2015/QH13", "36/2005/QH11", "kinh_te", 5, 0.72, 0.92),
        ("15/2023/QH15", "114/2025/QH15", "y_te", 4, 0.68, 0.92),
    ]

    idx_by_law: dict[str, list[int]] = defaultdict(list)
    split_by_idx: dict[int, Optional[str]] = {}
    for idx, r in enumerate(kb_rows):
        sp = get_split(r)
        split_by_idx[idx] = sp
        if sp is not None and is_practical_chunk(r):
            idx_by_law[str(r["so_hieu"])].append(idx)

    multi_topics: list[dict] = []
    used_chunks: set[str] = set()
    used_article_pairs: set[tuple[str, str, str, str]] = set()

    for law_a, law_b, dom, target_n, min_sim, max_sim in pair_recipes:
        list_a = idx_by_law.get(law_a, [])
        list_b = idx_by_law.get(law_b, [])
        if not list_a or not list_b:
            continue

        mat_a = kb_embeddings[list_a]
        mat_b = kb_embeddings[list_b]
        sim_matrix = mat_a @ mat_b.T  # Cosine similarity (vectors already L2-normalized)

        candidates_by_split: dict[str, list[tuple[float, int, int, str]]] = {
            "test_benchmark": [],
            "train_seed": [],
        }
        for ia_pos, doc_a in enumerate(list_a):
            sp_a = split_by_idx[doc_a]
            if sp_a is None:
                continue
            row_sims = sim_matrix[ia_pos]
            top_b_pos = np.argsort(row_sims)[::-1][:3]
            for ib_pos in top_b_pos:
                sim = float(row_sims[ib_pos])
                if not (min_sim <= sim <= max_sim):
                    continue
                doc_b = list_b[int(ib_pos)]
                if split_by_idx[doc_b] != sp_a:
                    continue
                candidates_by_split[sp_a].append((sim, doc_a, doc_b, sp_a))

        for sp_key in candidates_by_split:
            candidates_by_split[sp_key].sort(key=lambda x: x[0], reverse=True)

        # Cân bằng: lấy tối đa nửa số cặp ở test_benchmark (nếu đạt chuẩn cosine cao), phần còn lại lấy train_seed
        test_quota = target_n // 2
        ordered_candidates = (
            candidates_by_split["test_benchmark"][: test_quota * 4]
            + candidates_by_split["train_seed"]
            + candidates_by_split["test_benchmark"][test_quota * 4 :]
        )

        picked = 0
        picked_test = 0
        for sim, doc_a, doc_b, sp in ordered_candidates:
            if sp == "test_benchmark" and picked_test >= test_quota and len(candidates_by_split["train_seed"]) >= (target_n - test_quota):
                continue
            ra, rb = kb_rows[doc_a], kb_rows[doc_b]
            if ra["chunk_id"] in used_chunks or rb["chunk_id"] in used_chunks:
                continue
            art_pair = (ra["so_hieu"], str(ra["dieu_so"]), rb["so_hieu"], str(rb["dieu_so"]))
            if art_pair in used_article_pairs:
                continue

            used_chunks.add(ra["chunk_id"])
            used_chunks.add(rb["chunk_id"])
            used_article_pairs.add(art_pair)
            if sp == "test_benchmark":
                picked_test += 1

            law_a_vi = canonical_law_name(ra["so_hieu"], ra.get("law_name", ""))
            law_b_vi = canonical_law_name(rb["so_hieu"], rb.get("law_name", ""))
            multi_topics.append(
                {
                    "split_origin": sp,
                    "hop_type": "multi_hop",
                    "linh_vuc": dom,
                    "cosine_sim": round(sim, 4),
                    "chunk_ids": [ra["chunk_id"], rb["chunk_id"]],
                    "law_and_articles": f"(1) {ra['article_number']} — {law_a_vi}  +  (2) {rb['article_number']} — {law_b_vi}",
                    "situation_summary": f"[Văn bản 1] {ra['action_summary']}  <-->  [Văn bản 2] {rb['action_summary']}",
                    "penalty_info": f"[1] {format_penalty_brief(ra)}  ||  [2] {format_penalty_brief(rb)}",
                    "keywords_hint": ", ".join(((ra.get("keywords") or [])[:3] + (rb.get("keywords") or [])[:3])),
                }
            )
            picked += 1
            if picked >= target_n or len(multi_topics) >= total_pairs:
                break

    return multi_topics[:total_pairs]


def write_collaborator_packs(
    topics: list[dict],
    out_dir: Path,
    *,
    split_by: str = "mixed",
    num_packs: int = 7,
) -> list[dict]:
    """
    Chia bộ chủ đề thành nhiều gói nhỏ độc lập tại `data/human_review/packs/` cho nhiều người cùng làm.
    - `split_by="mixed"`: Chia round-robin thành `num_packs` gói (mặc định 7 gói), mỗi gói đều trộn đủ
      4 lĩnh vực, cả Single-Hop lẫn Multi-Hop và cả `test_benchmark` lẫn `train_seed`.
    - `split_by="domain"`: Chia thành 4 gói theo 4 lĩnh vực pháp lý.
    """
    packs_dir = out_dir / "packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    for old_f in packs_dir.glob("pack_*.*"):
        old_f.unlink()

    # Gán `topic_id` duy nhất toàn cục theo lĩnh vực + loại hop để dễ gộp lại ở Chặng 2
    dom_short = {
        "giao_thong": "GT",
        "hinh_su_dan_su": "HS",
        "kinh_te": "KT",
        "y_te": "YT",
    }
    counters: dict[tuple[str, str], int] = defaultdict(int)
    for t in topics:
        ds = dom_short.get(t["linh_vuc"], "OT")
        hp = "SH" if t["hop_type"] == "single_hop" else "MH"
        counters[(ds, hp)] += 1
        t["topic_id"] = f"{ds}_{hp}_{counters[(ds, hp)]:02d}"

    grouped_packs: list[tuple[str, str, list[dict]]] = []
    if split_by == "domain":
        for idx, dom in enumerate(sorted(DOMAIN_LABELS.keys()), start=1):
            dom_items = [t for t in topics if t["linh_vuc"] == dom]
            if dom_items:
                grouped_packs.append((f"pack_{idx:02d}_{dom}", f"Gói {idx:02d} — {DOMAIN_LABELS[dom]}", dom_items))
    else:
        n_packs = max(1, num_packs)
        # Sắp xếp xen kẽ lĩnh vực và loại hop trước khi chia round-robin để mỗi gói đều cân bằng
        singles = [t for t in topics if t["hop_type"] == "single_hop"]
        multis = [t for t in topics if t["hop_type"] == "multi_hop"]
        singles.sort(key=lambda x: (x["split_origin"], x["linh_vuc"], x["topic_id"]))
        multis.sort(key=lambda x: (x["split_origin"], x["linh_vuc"], x["topic_id"]))

        buckets: list[list[dict]] = [[] for _ in range(n_packs)]
        for i, t in enumerate(singles):
            buckets[i % n_packs].append(t)
        for j, t in enumerate(multis):
            # Phân bổ ngược chiều để tổng số câu mỗi gói chênh nhau tối đa 1 câu
            buckets[(n_packs - 1 - (j % n_packs)) % n_packs].append(t)

        for idx, items in enumerate(buckets, start=1):
            items.sort(key=lambda x: (0 if x["hop_type"] == "single_hop" else 1, x["linh_vuc"], x["topic_id"]))
            grouped_packs.append((f"pack_{idx:02d}_mixed", f"Gói {idx:02d} (Đa lĩnh vực)", items))

    fieldnames = [
        "topic_id",
        "split_origin",
        "hop_type",
        "linh_vuc",
        "chunk_ids",
        "law_and_articles",
        "situation_summary",
        "penalty_info",
        "your_question_1",
        "your_question_2_optional",
        "annotator_id",
    ]

    pack_summaries: list[dict] = []
    for file_stem, pack_title, items in grouped_packs:
        csv_path = packs_dir / f"{file_stem}.csv"
        md_path = packs_dir / f"{file_stem}.md"

        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for t in items:
                writer.writerow(
                    {
                        "topic_id": t["topic_id"],
                        "split_origin": t["split_origin"],
                        "hop_type": t["hop_type"],
                        "linh_vuc": t["linh_vuc"],
                        "chunk_ids": ";".join(t["chunk_ids"]),
                        "law_and_articles": t["law_and_articles"],
                        "situation_summary": t["situation_summary"],
                        "penalty_info": t["penalty_info"],
                        "your_question_1": "",
                        "your_question_2_optional": "",
                        "annotator_id": "",
                    }
                )

        n_sh = sum(1 for x in items if x["hop_type"] == "single_hop")
        n_mh = sum(1 for x in items if x["hop_type"] == "multi_hop")
        domains_in_pack = sorted({DOMAIN_LABELS.get(x["linh_vuc"], x["linh_vuc"]) for x in items})

        md_lines = [
            f"# {pack_title} — Gói Đặt Câu hỏi Pháp lý Thực tế ({len(items)} tình huống)",
            "",
            f"- **Phạm vi lĩnh vực trong gói:** {', '.join(domains_in_pack)}",
            f"- **Thành phần:** {n_sh} tình huống đơn điều luật + {n_mh} tình huống đa điều luật.",
            f"- **File điền câu hỏi:** `{file_stem}.csv` (mở bằng Excel, Google Sheets hoặc VS Code).",
            "",
            "## Lưu ý ngắn (chỉ mất 5–10 phút)",
            "- **KHÔNG bắt buộc điền hết tất cả các dòng!** Bạn chỉ cần chọn **5–10 tình huống** thấy gần gũi, dễ hiểu nhất và gõ câu hỏi tự nhiên vào cột `your_question_1` (dòng nào không thích cứ để trống).",
            "- Đặt câu hỏi ngắn gọn **5–18 từ**, giống như cách bạn gõ hỏi người quen hoặc ChatGPT/Google (vd: *\"Quên mang bảo hiểm xe máy bị phạt bao nhiêu?\"*, *\"Bị trừ hết điểm bằng lái thì bao lâu được thi lại?\"*).",
            "- **Không nêu số Điều/Khoản** trong câu hỏi. Có thể ghi tên hoặc biệt danh ngắn vào cột `annotator_id` để dự án thống kê số cộng tác viên tham gia.",
            "",
            "---",
            "",
        ]

        sh_items = [x for x in items if x["hop_type"] == "single_hop"]
        mh_items = [x for x in items if x["hop_type"] == "multi_hop"]

        if sh_items:
            md_lines.extend(["## Phần A: Tình huống Đơn Điều luật", ""])
            for t in sh_items:
                md_lines.extend(
                    [
                        f"### `{t['topic_id']}` | {DOMAIN_LABELS.get(t['linh_vuc'], t['linh_vuc'])}",
                        f"- **Văn bản:** {t['law_and_articles']}",
                        f"- **Ý chính:** {t['situation_summary']}",
                        f"- **Chế tài / Hệ quả:** {t['penalty_info']}",
                        "",
                    ]
                )

        if mh_items:
            md_lines.extend(["---", "", "## Phần B: Tình huống Đa Điều luật (hỏi kết hợp cả 2 ý)", ""])
            for t in mh_items:
                md_lines.extend(
                    [
                        f"### `{t['topic_id']}` | {DOMAIN_LABELS.get(t['linh_vuc'], t['linh_vuc'])}",
                        f"- **2 Văn bản liên kết:** {t['law_and_articles']}",
                        f"- **Ý chính 2 vế:** {t['situation_summary']}",
                        f"- **Chế tài / Hệ quả 2 vế:** {t['penalty_info']}",
                        "",
                    ]
                )

        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        pack_summaries.append(
            {
                "file_stem": file_stem,
                "total": len(items),
                "single_hop": n_sh,
                "multi_hop": n_mh,
                "domains": len(domains_in_pack),
            }
        )

    # Viết 1 file hướng dẫn chung ngắn gọn cho cả nhóm cộng tác viên
    guide_lines = [
        "# Hướng dẫn Cộng tác viên Đóng góp Câu hỏi Pháp lý Thực tế",
        "",
        "Cảm ơn bạn đã hỗ trợ thu thập câu hỏi đời thường cho dự án nghiên cứu **Vietnam Legal AI**!",
        "",
        "## Cách tham gia (chỉ mất 5–10 phút)",
        "1. Nhận **1 cặp file** được phân công (ví dụ `pack_01_mixed.md` để đọc tình huống + `pack_01_mixed.csv` để gõ câu hỏi).",
        "2. **Không cần trả lời tất cả!** Trong 12 tình huống của gói, bạn chỉ cần chọn những tình huống thấy gần gũi nhất (tùy ý 5–12 câu), bỏ trống các dòng còn lại.",
        "3. Gõ câu hỏi vào cột **`your_question_1`** theo đúng ngôn ngữ tự nhiên bạn hay hỏi ngoài đời (5–18 từ, không cần chép từ hàn lâm, không ghi số Điều/Khoản).",
        "4. Ghi biệt danh ngắn vào cột **`annotator_id`** (vd: `user_01`, `minh`) rồi gửi lại file `.csv`.",
        "",
        "## Danh sách các gói hiện có",
        "",
        "| Gói | File đọc | File điền (CSV) | Tổng chủ đề | Đơn điều luật | Đa điều luật |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for ps in pack_summaries:
        guide_lines.append(
            f"| `{ps['file_stem']}` | `{ps['file_stem']}.md` | `{ps['file_stem']}.csv` | {ps['total']} | {ps['single_hop']} | {ps['multi_hop']} |"
        )
    (packs_dir / "HUONG_DAN_CONG_TAC_VIEN.md").write_text("\n".join(guide_lines), encoding="utf-8")

    return pack_summaries


def write_reading_guide_and_template(topics: list[dict], out_dir: Path) -> None:
    """Xuất bản tổng hợp `reading_guide_for_queries.md` và `my_real_queries_template.csv`."""
    csv_path = out_dir / "my_real_queries_template.csv"
    md_path = out_dir / "reading_guide_for_queries.md"

    # 1. Xuất CSV UTF-8-SIG cho Excel / VS Code
    fieldnames = [
        "topic_id",
        "split_origin",
        "hop_type",
        "linh_vuc",
        "chunk_ids",
        "law_and_articles",
        "situation_summary",
        "penalty_info",
        "your_question_1",
        "your_question_2_optional",
        "annotator_id",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for t in topics:
            writer.writerow(
                {
                    "topic_id": t["topic_id"],
                    "split_origin": t["split_origin"],
                    "hop_type": t["hop_type"],
                    "linh_vuc": t["linh_vuc"],
                    "chunk_ids": ";".join(t["chunk_ids"]),
                    "law_and_articles": t["law_and_articles"],
                    "situation_summary": t["situation_summary"],
                    "penalty_info": t["penalty_info"],
                    "your_question_1": "",
                    "your_question_2_optional": "",
                    "annotator_id": "",
                }
            )

    # 2. Xuất tài liệu đọc Markdown trình bày rõ ràng, ẩn `raw_text`
    lines: list[str] = [
        "# Tài liệu Đọc Tình huống Pháp lý để Tác giả Đặt Câu hỏi Thật (Human-in-the-Loop)",
        "",
        "## Hướng dẫn nhanh (chỉ mất ~25–35 phút cho 30–60 câu)",
        "1. Mở song song file này để đọc nhanh ý chính và mở file `my_real_queries_template.csv` (bằng Excel hoặc VS Code) để gõ câu hỏi vào cột **`your_question_1`**.",
        "2. **Tại sao không hiển thị `raw_text` gốc ở đây?** Để bạn **không bị ảnh hưởng bởi câu chữ hàn lâm của luật**, giúp câu hỏi bạn gõ có ngôn ngữ tự nhiên ngoài đời thực (*low lexical overlap*).",
        "3. **Cách đặt câu hỏi tốt nhất:**",
        "   - Viết ngắn gọn **5–18 từ** theo đúng cách người dân hay hỏi (có thể lược chủ ngữ, dùng từ đời thường như *bằng lái, sổ đỏ, tông xe, quỵt tiền, đi tù, phạt bao nhiêu...*).",
        "   - **Không nêu số Điều/Khoản** trong câu hỏi.",
        "   - Với phần **Phần II (Đa điều luật — `MH_xx`)**: hãy đặt 1 câu hỏi tình huống chạm tới **cả 2 ý** (ví dụ vừa hỏi có được phép/vi phạm không theo Luật, vừa hỏi bị phạt bao nhiêu tiền hoặc có đi tù không theo Nghị định/BLHS).",
        "   - Bạn không bắt buộc phải điền đủ cả 60 dòng: ưu tiên điền tối thiểu **20 dòng `test_benchmark`** và **15–20 dòng `train_seed`** (có cả `SH_` và `MH_`) là đủ chất liệu vàng cho Chặng 2!",
        "",
        "---",
        "",
        "## Phần I: 40 Chủ đề Đơn Điều luật (`Single-Hop`)",
        "",
    ]

    for t in [x for x in topics if x["hop_type"] == "single_hop"]:
        role_tag = "Đề thi Benchmark thật (`test_real_queries`)" if t["split_origin"] == "test_benchmark" else "Mẫu dạy phong cách (`few-shot train_seed`)"
        lines.extend(
            [
                f"### `{t['topic_id']}` | {DOMAIN_LABELS.get(t['linh_vuc'], t['linh_vuc'])} — *{role_tag}*",
                f"- **Tham chiếu:** {t['law_and_articles']}",
                f"- **Ý chính tình huống:** {t['situation_summary']}",
                f"- **Chế tài / Hệ quả:** {t['penalty_info']}",
                f"- **Gợi ý chủ đề:** _{t['keywords_hint']}_",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## Phần II: 20 Cặp Chủ đề Đa Điều luật (`Multi-Hop Cross-Article`)",
            "",
        ]
    )

    for t in [x for x in topics if x["hop_type"] == "multi_hop"]:
        role_tag = "Đề thi Multi-Hop thật (`test_benchmark`)" if t["split_origin"] == "test_benchmark" else "Mẫu dạy Multi-Hop (`few-shot train_seed`)"
        lines.extend(
            [
                f"### `{t['topic_id']}` | {DOMAIN_LABELS.get(t['linh_vuc'], t['linh_vuc'])} (Cosine={t.get('cosine_sim')}) — *{role_tag}*",
                f"- **2 Điều luật liên kết:** {t['law_and_articles']}",
                f"- **Tóm tắt 2 vế:** {t['situation_summary']}",
                f"- **Chế tài / Hệ quả 2 vế:** {t['penalty_info']}",
                "",
            ]
        )

    md_path.write_text("\n".join(lines), encoding="utf-8")


def write_spot_check_50(test_rows: list[dict], kb_by_id: dict[str, dict], out_dir: Path, seed: int = 42) -> None:
    """Trích phân tầng 50 mẫu từ `test.jsonl` kèm `raw_text` gốc để tác giả chấm tay độc lập."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in test_rows:
        buckets[(str(r.get("linh_vuc") or ""), str(r.get("question_type") or ""))].append(r)

    for grp in buckets.values():
        rng.shuffle(grp)

    total_test = len(test_rows)
    picked: list[dict] = []
    leftovers: list[dict] = []

    for key in sorted(buckets.keys()):
        grp = buckets[key]
        take = max(1, round(50 * len(grp) / max(1, total_test)))
        picked.extend(grp[:take])
        leftovers.extend(grp[take:])

    rng.shuffle(leftovers)
    if len(picked) < 50:
        picked.extend(leftovers[: 50 - len(picked)])
    elif len(picked) > 50:
        rng.shuffle(picked)
        picked = picked[:50]

    picked.sort(key=lambda x: (str(x.get("linh_vuc")), str(x.get("question_type")), str(x["qa_id"])))

    out_path = out_dir / "spot_check_50.csv"
    fieldnames = [
        "check_id",
        "qa_id",
        "linh_vuc",
        "question_type",
        "law_and_article",
        "question",
        "short_answer",
        "answer",
        "source_raw_text",
        "human_verdict_PASS_or_FAIL",
        "human_note",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, r in enumerate(picked, start=1):
            kb = kb_by_id[r["chunk_id"]]
            writer.writerow(
                {
                    "check_id": f"SC_{i:02d}",
                    "qa_id": r["qa_id"],
                    "linh_vuc": r["linh_vuc"],
                    "question_type": r["question_type"],
                    "law_and_article": f"{r['article_number']} — {r['law_name']}",
                    "question": r["question"],
                    "short_answer": r["short_answer"],
                    "answer": r["answer"],
                    "source_raw_text": kb.get("raw_text", ""),
                    "human_verdict_PASS_or_FAIL": "",
                    "human_note": "",
                }
            )


def write_abstention_template(out_dir: Path) -> None:
    """Xuất khung 30 câu hỏi ngoài phạm vi 11 bộ luật để đo `Abstention Rate` ở Giai đoạn 7."""
    out_path = out_dir / "abstention_template.csv"
    fieldnames = [
        "abs_id",
        "out_of_scope_domain",
        "suggested_subtopics",
        "hint",
        "your_out_of_scope_question",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        idx = 1
        for domain_name, subtopics, hint in OUT_OF_SCOPE_TOPICS:
            for _ in range(5):
                writer.writerow(
                    {
                        "abs_id": f"ABS_{idx:02d}",
                        "out_of_scope_domain": domain_name,
                        "suggested_subtopics": subtopics,
                        "hint": hint,
                        "your_out_of_scope_question": "",
                    }
                )
                idx += 1


def write_vague_self_ref_audit(train_rows: list[dict], test_rows: list[dict], out_dir: Path) -> int:
    """Ghi lại danh sách chính xác các câu hỏi còn dính từ tự quy chiếu mờ để xử lý ở Chặng 2."""
    flagged: list[dict] = []
    for split_name, rows in (("train", train_rows), ("test", test_rows)):
        for r in rows:
            m = VAGUE_SELF_REF_RE.search(r.get("question") or "")
            if m:
                flagged.append(
                    {
                        "split": split_name,
                        "qa_id": r["qa_id"],
                        "chunk_id": r["chunk_id"],
                        "matched_phrase": m.group(0),
                        "question": r["question"],
                        "short_answer": r["short_answer"],
                    }
                )
    out_path = out_dir / "vague_self_ref_audit.json"
    out_path.write_text(json.dumps(flagged, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(flagged)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chang 1 (Phase 4.6): Xuat goi tai lieu doc & phieu cham tay cho tac gia (Human-in-the-Loop)"
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Thu muc xuat goi human review (mac dinh: data/human_review)",
    )
    p.add_argument(
        "--split-by",
        choices=("mixed", "domain"),
        default="mixed",
        help="Cach chia goi cong tac vien: mixed (tron deu 4 linh vuc) hoac domain (4 goi theo linh vuc)",
    )
    p.add_argument(
        "--num-packs",
        type=int,
        default=7,
        help="So goi file chia nho khi dung --split-by mixed (mac dinh: 7)",
    )
    p.add_argument(
        "--single-per-split",
        type=int,
        default=32,
        help="So chu de don cho moi tap train_seed / test_benchmark (mac dinh: 32 -> tong 64 don + 20 da dieu luat = 84)",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed co dinh de tai lap 100%%")
    p.add_argument("--verbose", action="store_true", help="Bat debug log")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)

    out_dir = args.output_dir if args.output_dir.is_absolute() else (BASE_DIR / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kb_rows = load_jsonl(KB_PATH)
    kb_by_id = {r["chunk_id"]: r for r in kb_rows}
    train_rows = load_jsonl(DATASET_DIR / "train.jsonl")
    test_rows = load_jsonl(DATASET_DIR / "test.jsonl")

    emb_path = INDEX_DIR / "kb_embeddings.npy"
    if not emb_path.exists():
        logger.error("Khong tim thay %s. Hay hoan tat Giai doan 5 truoc.", emb_path)
        return 1
    kb_embeddings = np.asarray(np.load(emb_path), dtype=np.float32)

    train_articles = {(str(r["so_hieu"]), str(r["dieu_so"])) for r in train_rows}
    test_articles = {(str(r["so_hieu"]), str(r["dieu_so"])) for r in test_rows}
    assert not (train_articles & test_articles), "Phat hien overlap Dieu giua train va test!"

    single_topics = select_single_hop_topics(
        kb_rows,
        train_articles,
        test_articles,
        per_split_count=args.single_per_split,
        seed=args.seed,
    )
    multi_topics = select_multi_hop_topics(
        kb_rows,
        kb_embeddings,
        train_articles,
        test_articles,
        total_pairs=20,
    )
    all_topics = single_topics + multi_topics

    pack_summaries = write_collaborator_packs(
        all_topics,
        out_dir,
        split_by=args.split_by,
        num_packs=args.num_packs,
    )
    write_reading_guide_and_template(all_topics, out_dir)
    write_spot_check_50(test_rows, kb_by_id, out_dir, seed=args.seed)
    write_abstention_template(out_dir)
    n_vague = write_vague_self_ref_audit(train_rows, test_rows, out_dir)

    logger.info(
        "=== HOAN TAT CHANG 1 — HUMAN-IN-THE-LOOP KIT (%s) ===\n"
        "  1. packs/ (%d goi %s)            : %d chu de (%d single-hop + %d multi-hop, ~%d cau/goi)\n"
        "  2. reading_guide_for_queries.md  &  my_real_queries_template.csv (ban tong hop)\n"
        "  3. spot_check_50.csv             : 50 mau test phan tang kem raw_text de cham tay PASS/FAIL\n"
        "  4. abstention_template.csv       : 30 khung cau hoi ngoai pham vi 11 bo luat\n"
        "  5. vague_self_ref_audit.json     : %d mau tu quy chieu mo da danh dau de don o Chang 2",
        out_dir,
        len(pack_summaries),
        args.split_by,
        len(all_topics),
        len(single_topics),
        len(multi_topics),
        round(len(all_topics) / max(1, len(pack_summaries))),
        n_vague,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
