"""
Dataset v3.0 — Chặng 2A (Option 3 & Option 2): Thu thập, Lọc PII & Phân luồng Câu hỏi Công khai từ Hugging Face Hub.

Nguyên tắc khoa học & đạo đức dữ liệu:
  1. Chỉ khai thác các tập dữ liệu công khai hợp lệ trên Hugging Face Hub qua `datasets` API (streaming nhẹ).
  2. CHỈ LẤY CÂU HỎI, TUYỆT ĐỐI BỎ CÂU TRẢ LỜI CŨ từ nguồn web/diễn đàn (tránh Temporal Drift / sai luật 2024-2025).
  3. Ẩn danh thông tin cá nhân (PII Scrubbing: SĐT, CCCD, email, URL, biển số xe) & khử trùng tuyệt đối với v2.1.
  4. Phân luồng thành 3 đầu ra sạch tại `data/dataset/v3_staging/`:
     - `public_human_queries_for_tree.jsonl`: ~250–300 câu hỏi đời thực đa dạng để re-fit Decision Tree v3.0.
     - `public_candidates_routed.jsonl`: Ứng viên đã gắn `route_hint` (`in_scope_candidate` vs `out_of_scope_candidate`)
       kèm Top-3 BM25 trên 11 bộ luật hiện tại.
     - `external_ood_candidates.jsonl`: ~150 câu hỏi từ Zalo Legal / ALQAC phục vụ External OOD Benchmark (Option 2).

Cách chạy:
  python src/curation/crawl_public_queries.py
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Optional
import unicodedata

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, INDEX_DIR
from src.common.io_utils import load_jsonl, setup_logging, write_jsonl
from src.retrieval.retriever import HybridRetriever

DEFAULT_STAGING_DIR = DATASET_DIR / "v3_staging"
DEFAULT_TREE_OUT = DEFAULT_STAGING_DIR / "public_human_queries_for_tree.jsonl"
DEFAULT_ROUTED_OUT = DEFAULT_STAGING_DIR / "public_candidates_routed.jsonl"
DEFAULT_OOD_OUT = DEFAULT_STAGING_DIR / "external_ood_candidates.jsonl"
DEFAULT_STATS_OUT = DEFAULT_STAGING_DIR / "public_crawl_stats.json"

# Các nguồn công khai hợp lệ trên Hugging Face Hub (tải đúng file queries nhẹ bằng hf_hub_download)
COMMUNITY_TSV_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "repo": "phamson02/tuvanphapluat",
        "filename": "processed/train_queries.tsv",
        "kind": "community_tvpl",
        "target": 320,
    },
    {
        "repo": "phamson02/tuvanphapluat",
        "filename": "processed/test_queries.tsv",
        "kind": "community_tvpl",
        "target": 120,
    },
)

OOD_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "repo": "GreenNode/zalo-ai-legal-text-retrieval-vn",
        "filename": "queries.jsonl",
        "kind": "ood_zalo",
        "target": 180,
    },
    {
        "repo": "another-symato/VMTEB-ALQAC-retrieval",
        "config": "queries",
        "kind": "ood_alqac",
        "target": 120,
    },
)

# Regex kiểm tra tiếng Việt có dấu & lọc PII
VI_ACCENT_RE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)
PII_EMAIL_RE = re.compile(r"\b[\w.\-+]+@[\w\-]+\.[\w.\-]+\b")
PII_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PII_PHONE_RE = re.compile(r"(?:\+84|0)(?:3|5|7|8|9)\d{8}\b")
PII_CCCD_RE = re.compile(r"\b\d{9,12}\b")
PII_PLATE_RE = re.compile(r"\b\d{2}[A-ZĐ]\d?[-.\s]?\d{3}\.?\d{2}\b")

# Các cụm từ lỗi thời / văn bản cũ / tiêu đề SEO biên tập viên không mang giọng người dân hỏi
OLD_LAW_REF_RE = re.compile(
    r"(\b\d+/\d{4}/(?:nđ-cp|tt-|qh\d+|qđ-)|\bnghị định\s+\d+|\bthông tư\s+\d+|\bquyết định\s+\d+)",
    re.IGNORECASE,
)

SEO_TITLE_RE = re.compile(
    r"(được quy định như thế nào|gồm những (?:gì|ai|thành viên|nội dung|trường hợp nào)|"
    r"cơ quan nào (?:thực hiện|có thẩm quyền)|thẩm quyền giải quyết|hình thức xử phạt bổ sung đối với|"
    r"trình tự (?:cấp|thực hiện|giải quyết)|hội đồng nhân dân|ủy ban nhân dân|bộ trưởng|"
    r"văn phòng bộ|cục [a-zà-ỹ]+|tổng cục|sở [a-zà-ỹ]+|bộ văn hóa|bộ quốc phòng|bộ công thương|"
    r"ủy ban chứng khoán|khí tượng thủy văn|hài cốt liệt sĩ)",
    re.IGNORECASE,
)

EVERYDAY_LIFE_SIGNAL_RE = re.compile(
    r"\b(tôi|mình|em|anh|chị|vợ|chồng|con|bố|mẹ|gia đình|hàng xóm|công ty|doanh nghiệp|"
    r"xe máy|ô tô|xe đạp|bằng lái|đèn đỏ|nồng độ cồn|giết người|lừa đảo|trộm cắp|đánh nhau|ma túy|"
    r"bệnh viện|bác sĩ|khám bệnh|chữa bệnh|thuốc|đi tù|phạt bao nhiêu|bị phạt|bị xử|bị gì|bị sao|"
    r"có bị|có được|được không|làm sao|bao lâu|mấy năm|mấy tháng|mấy ngày|ly hôn|sổ đỏ|đất đai|"
    r"thử việc|nghỉ việc|thai sản|bảo hiểm|thuế|tạm trú|căn cước|hợp đồng|mua bán|vay tiền)\b",
    re.IGNORECASE,
)

# Từ khóa nhận diện nhanh 6 lĩnh vực ngoài phạm vi 11 bộ luật (dùng cho Scope Routing sơ bộ)
OOS_DOMAIN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("lao_dong", re.compile(r"\b(hợp đồng lao động|thử việc|nghỉ phép năm|tăng ca|làm thêm giờ|sa thải|trợ cấp thôi việc|bộ luật lao động|nợ lương|đơn phương chấm dứt hợp đồng lao động)\b", re.IGNORECASE)),
    ("dat_dai", re.compile(r"\b(sổ đỏ|sổ hồng|đất nông nghiệp|đất thổ cư|tách thửa|chuyển mục đích sử dụng đất|thu hồi đất|luật đất đai|quyền sử dụng đất|tranh chấp đất)\b", re.IGNORECASE)),
    ("hon_nhan", re.compile(r"\b(ly hôn|nuôi con|cấp dưỡng|kết hôn|tài sản chung vợ chồng|luật hôn nhân|ngoại tình|tảo hôn)\b", re.IGNORECASE)),
    ("thue", re.compile(r"\b(thuế thu nhập cá nhân|thuế tncn|giảm trừ gia cảnh|quyết toán thuế|thuế gtgt|mã số thuế|hoàn thuế)\b", re.IGNORECASE)),
    ("cu_tru_can_cuoc", re.compile(r"\b(tạm trú|thường trú|hộ khẩu|thẻ căn cước|cccd|luật cư trú|luật căn cước)\b", re.IGNORECASE)),
    ("bhxh", re.compile(r"\b(bảo hiểm xã hội|bhxh|thai sản|lương hưu|trợ cấp thất nghiệp|bảo hiểm thất nghiệp|bảo hiểm y tế|bhyt)\b", re.IGNORECASE)),
)


def scrub_pii(text: str) -> tuple[str, bool]:
    """Chuẩn hóa Unicode NFC & ẩn danh PII (email, URL, SĐT, CCCD, biển số xe)."""
    t = unicodedata.normalize("NFC", text or "")
    t = re.sub(r"\s+", " ", t.strip())
    had_pii = False
    for pat, repl in (
        (PII_URL_RE, ""),
        (PII_EMAIL_RE, "[email]"),
        (PII_PHONE_RE, "[sđt]"),
        (PII_PLATE_RE, "[biển số]"),
        (PII_CCCD_RE, "[số giấy tờ]"),
    ):
        new_t, n = pat.subn(repl, t)
        if n > 0:
            had_pii = True
            t = new_t
    t = re.sub(r"\s+", " ", t).strip()
    return t, had_pii


def normalize_dedup_key(text: str) -> str:
    s = re.sub(r"[^\wà-ỹÀ-Ỹ\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def extract_question_from_record(rec: dict[str, Any]) -> Optional[str]:
    """Tự động trích xuất câu hỏi người dùng từ nhiều định dạng schema Hugging Face khác nhau."""
    for key in ("question", "query", "prompt", "instruction", "title", "Question", "Query", "input"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            # Loại bỏ tiền tố thừa kiểu "Câu hỏi: " nếu có
            q = re.sub(r"^(?:câu hỏi|hỏi|question)\s*[:\-–]\s*", "", val.strip(), flags=re.IGNORECASE)
            if q:
                return q

    for conv_key in ("messages", "conversations", "chat"):
        conv = rec.get(conv_key)
        if isinstance(conv, list):
            for turn in conv:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("role") or turn.get("from") or "").lower()
                if role in ("user", "human"):
                    content = str(turn.get("content") or turn.get("value") or "").strip()
                    if content:
                        return content
    return None


def is_valid_vietnamese_question(
    text: str,
    *,
    min_words: int = 6,
    max_words: int = 32,
    strict_colloquial: bool = False,
) -> bool:
    """Lọc câu hỏi tiếng Việt sạch, độ dài hợp lý, loại bỏ tiêu đề SEO/hành chính khi cần."""
    if not text or len(VI_ACCENT_RE.findall(text)) < 3:
        return False
    words = text.split()
    if not (min_words <= len(words) <= max_words):
        return False
    if any(bad in text for bad in ("[email]", "[sđt]", "[số giấy tờ]", "```", "http")):
        return False
    if strict_colloquial:
        if SEO_TITLE_RE.search(text) or OLD_LAW_REF_RE.search(text):
            return False
        if not EVERYDAY_LIFE_SIGNAL_RE.search(text):
            return False
    # Ưu tiên câu có dấu hỏi hoặc từ nghi vấn tiếng Việt rõ ràng
    if "?" in text:
        return True
    q_markers = re.compile(
        r"\b(là gì|như thế nào|thế nào|ra sao|bao nhiêu|bao lâu|mấy|khi nào|ở đâu|ai|có được|được không|có phải|có bị|bị gì|bị sao|phạt)\b",
        re.IGNORECASE,
    )
    return bool(q_markers.search(text))


def detect_oos_domain(question: str) -> Optional[str]:
    for domain_name, pat in OOS_DOMAIN_RULES:
        if pat.search(question):
            return domain_name
    return None


def load_existing_v21_keys(dataset_dir: Path = DATASET_DIR) -> set[str]:
    keys: set[str] = set()
    for fname in ("train.jsonl", "test.jsonl", "test_real_queries.jsonl", "test_multihop.jsonl"):
        p = dataset_dir / fname
        if not p.exists():
            continue
        for r in load_jsonl(p):
            for col in ("question", "question_raw"):
                val = str(r.get(col) or "").strip()
                if val:
                    keys.add(normalize_dedup_key(val))
    return keys


def fetch_from_hf_file(
    repo_id: str,
    filename: str,
    kind: str,
    *,
    target: int,
    seen_keys: set[str],
    seed: int,
    logger,
) -> list[dict[str, Any]]:
    """Tải trực tiếp 1 file `.tsv` hoặc `.jsonl` nhẹ từ Hugging Face Hub, lấy mẫu ngẫu nhiên đa dạng & lọc PII."""
    import os
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    from huggingface_hub import hf_hub_download

    try:
        local_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
    except Exception as exc:
        logger.warning("[%s/%s] Khong tai duoc: %s", repo_id, filename, exc)
        return []

    raw_questions: list[str] = []
    if filename.endswith(".tsv"):
        for ln in local_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split("\t")
            if len(parts) >= 2:
                q_cand = parts[1].strip()
            else:
                q_cand = parts[0].strip()
            if q_cand and q_cand.lower() not in ("query", "question", "text"):
                raw_questions.append(q_cand)
    elif filename.endswith(".jsonl"):
        for ln in local_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            q_cand = extract_question_from_record(rec) or str(rec.get("text") or "").strip()
            if q_cand:
                raw_questions.append(q_cand)

    # Trộn ngẫu nhiên với seed cố định để lấy mẫu đại diện toàn bộ tập thay vì chỉ 200 dòng đầu cùng chủ đề
    rng = random.Random(seed)
    rng.shuffle(raw_questions)

    collected: list[dict[str, Any]] = []
    pii_scrubbed = 0
    strict_colloq = kind == "community_tvpl"
    for q_raw in raw_questions:
        if len(collected) >= target:
            break
        q_clean, had_pii = scrub_pii(q_raw)
        if had_pii:
            pii_scrubbed += 1
        if not is_valid_vietnamese_question(q_clean, strict_colloquial=strict_colloq):
            continue
        dkey = normalize_dedup_key(q_clean)
        if not dkey or dkey in seen_keys:
            continue
        seen_keys.add(dkey)
        collected.append(
            {
                "source_repo": repo_id,
                "source_split": filename,
                "source_kind": kind,
                "question": q_clean,
                "word_count": len(q_clean.split()),
                "has_old_law_ref": bool(OLD_LAW_REF_RE.search(q_clean)),
            }
        )

    logger.info(
        "[%s/%s] total_raw=%d | collected=%d | pii_scrubbed=%d",
        repo_id,
        filename,
        len(raw_questions),
        len(collected),
        pii_scrubbed,
    )
    return collected


def fetch_from_hf_dataset_config(
    repo_id: str,
    config_name: str,
    kind: str,
    *,
    target: int,
    seen_keys: set[str],
    seed: int,
    logger,
) -> list[dict[str, Any]]:
    """Tải 1 config công khai (vd `queries` của VMTEB-ALQAC-retrieval) và lọc sạch PII."""
    import os
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    from datasets import load_dataset

    ds = None
    used_split = None
    for split_try in ("test", "queries", "train", "validation"):
        try:
            ds = load_dataset(repo_id, name=config_name, split=split_try)
            used_split = split_try
            break
        except Exception:
            continue
    if ds is None:
        logger.warning("[%s (%s)] Khong tai duoc config. Bo qua.", repo_id, config_name)
        return []

    raw_questions: list[str] = []
    for rec in ds:
        q_cand = extract_question_from_record(rec) or str(rec.get("text") or "").strip()
        if q_cand:
            raw_questions.append(q_cand)

    rng = random.Random(seed)
    rng.shuffle(raw_questions)
    collected: list[dict[str, Any]] = []
    pii_scrubbed = 0
    strict_colloq = kind == "community_tvpl"
    for q_raw in raw_questions:
        if len(collected) >= target:
            break
        q_clean, had_pii = scrub_pii(q_raw)
        if had_pii:
            pii_scrubbed += 1
        if not is_valid_vietnamese_question(q_clean, strict_colloquial=strict_colloq):
            continue
        dkey = normalize_dedup_key(q_clean)
        if not dkey or dkey in seen_keys:
            continue
        seen_keys.add(dkey)
        collected.append(
            {
                "source_repo": repo_id,
                "source_split": f"{config_name}:{used_split}",
                "source_kind": kind,
                "question": q_clean,
                "word_count": len(q_clean.split()),
                "has_old_law_ref": bool(OLD_LAW_REF_RE.search(q_clean)),
            }
        )

    logger.info(
        "[%s (%s:%s)] total_raw=%d | collected=%d | pii_scrubbed=%d",
        repo_id,
        config_name,
        used_split,
        len(raw_questions),
        len(collected),
        pii_scrubbed,
    )
    return collected


def route_with_bm25(
    records: list[dict[str, Any]],
    retriever: HybridRetriever,
    *,
    bm25_in_scope_threshold: float = 12.0,
) -> list[dict[str, Any]]:
    """Chấm BM25 Top-3 trên 11 bộ luật hiện có & gắn nhãn phân luồng sơ bộ."""
    routed: list[dict[str, Any]] = []
    for idx, r in enumerate(records, start=1):
        q = r["question"]
        oos_dom = detect_oos_domain(q)
        hits = retriever.search(q, mode="bm25", top_k=3)
        top_score = float(hits[0].get("bm25_score") or 0.0) if hits else 0.0

        if oos_dom is not None:
            route = "out_of_scope_candidate"
        elif top_score >= bm25_in_scope_threshold:
            route = "in_scope_candidate"
        else:
            route = "uncertain_low_bm25"

        routed.append(
            {
                "pub_id": f"PUB_{idx:04d}",
                **r,
                "oos_domain_hint": oos_dom or "",
                "bm25_top1_score": round(top_score, 3),
                "route_hint": route,
                "top3_bm25": [
                    {
                        "chunk_id": h["chunk_id"],
                        "so_hieu": h.get("so_hieu", ""),
                        "dieu_so": h.get("dieu_so", ""),
                        "article_number": h.get("article_number", ""),
                        "bm25_score": h.get("bm25_score", 0.0),
                    }
                    for h in hits
                ],
            }
        )
    return routed


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Dataset v3.0 — Thu thập & phân luồng câu hỏi công khai từ HF Hub")
    parser.add_argument("--tree-target", type=int, default=260, help="Số câu hỏi cộng đồng đưa vào re-fit Decision Tree")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tree-out", type=Path, default=DEFAULT_TREE_OUT)
    parser.add_argument("--routed-out", type=Path, default=DEFAULT_ROUTED_OUT)
    parser.add_argument("--ood-out", type=Path, default=DEFAULT_OOD_OUT)
    parser.add_argument("--stats-out", type=Path, default=DEFAULT_STATS_OUT)
    args = parser.parse_args(argv)

    logger = setup_logging("crawl_public_queries")
    seen_keys = load_existing_v21_keys(DATASET_DIR)
    logger.info("Da nap %d khoa chong trung tu Dataset v2.1.", len(seen_keys))

    community_rows: list[dict[str, Any]] = []
    for spec in COMMUNITY_TSV_SOURCES:
        batch = fetch_from_hf_file(
            spec["repo"],
            spec["filename"],
            spec["kind"],
            target=spec["target"],
            seen_keys=seen_keys,
            seed=args.seed,
            logger=logger,
        )
        community_rows.extend(batch)

    ood_rows: list[dict[str, Any]] = []
    for spec in OOD_SOURCES:
        if "filename" in spec:
            batch = fetch_from_hf_file(
                spec["repo"],
                spec["filename"],
                spec["kind"],
                target=spec["target"],
                seen_keys=seen_keys,
                seed=args.seed,
                logger=logger,
            )
        else:
            batch = fetch_from_hf_dataset_config(
                spec["repo"],
                spec["config"],
                spec["kind"],
                target=spec["target"],
                seen_keys=seen_keys,
                seed=args.seed,
                logger=logger,
            )
        ood_rows.extend(batch)

    retriever = HybridRetriever(index_dir=INDEX_DIR, load_encoder=False)
    routed_community = route_with_bm25(community_rows, retriever)
    routed_ood = route_with_bm25(ood_rows, retriever)

    # Chọn tập câu hỏi cộng đồng sạch, KHÔNG trích số hiệu luật cũ để re-fit Decision Tree
    rng = random.Random(args.seed)
    tree_pool = [r for r in routed_community if not r.get("has_old_law_ref")]
    # Nếu nguồn community ít hơn kỳ vọng, bổ sung thêm câu đời thường từ OOD Zalo (không nhắc số hiệu luật)
    if len(tree_pool) < args.tree_target:
        extra_ood = [r for r in routed_ood if not r.get("has_old_law_ref")]
        tree_pool.extend(extra_ood)

    rng.shuffle(tree_pool)
    tree_selected = tree_pool[: args.tree_target]

    args.tree_out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(tree_selected, args.tree_out)
    write_jsonl(routed_community, args.routed_out)
    write_jsonl(routed_ood, args.ood_out)

    stats = {
        "community_total": len(routed_community),
        "community_by_repo": dict(Counter(r["source_repo"] for r in routed_community)),
        "community_by_route": dict(Counter(r["route_hint"] for r in routed_community)),
        "community_oos_domains": dict(Counter(r["oos_domain_hint"] for r in routed_community if r["oos_domain_hint"])),
        "ood_total": len(routed_ood),
        "ood_by_repo": dict(Counter(r["source_repo"] for r in routed_ood)),
        "ood_by_route": dict(Counter(r["route_hint"] for r in routed_ood)),
        "tree_selected_count": len(tree_selected),
        "tree_selected_by_repo": dict(Counter(r["source_repo"] for r in tree_selected)),
    }
    args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("=== HOAN THANH THU THAP NGUON CONG KHAI ===")
    logger.info("Stats: %s", json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
