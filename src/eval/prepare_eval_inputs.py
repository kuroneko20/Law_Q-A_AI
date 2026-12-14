"""
Pipeline II — Stage 8A: Đóng gói Đầu vào Đánh giá End-to-End (`eval_inputs.jsonl`).

Chạy hoàn toàn trên CPU máy cá nhân (< 20 giây) bằng cách tái sử dụng:
- `HybridRetriever` (`faiss.index` + `bm25.pkl` + `test_*_query_embeddings.npy`)
- `src/training/prompt_templates.py` (`build_raft_messages` — 0% Prompt Skew so với Stage 7)

Đóng gói đầy đủ 5 lát cắt đánh giá đóng băng:
  1. `test` (687 mẫu): End-to-End Hybrid RRF Top-5
  2. `test_real_clean` (26 mẫu): Câu hỏi thật từ 6 người (bản sạch)
  3. `test_real_raw` (26 mẫu): Câu hỏi thật từ 6 người (`question_raw` nguyên bản có typo/khẩu ngữ)
  4. `test_multihop` (41 mẫu): Câu hỏi đa điều luật (>= 2 Điều)
  5. `test_abstention` (30 mẫu): Câu hỏi ngoài phạm vi 11 bộ luật (`data/human_review/abstention_template.csv`)

Mỗi mẫu ghi rõ `retrieval_status` (`full_hit` / `partial_hit` / `miss` / `out_of_scope`) để
`src/eval/evaluate.py` chấm đồng thời cả End-to-End RAG lẫn Pure Generation (Oracle-Hit)
và Graceful Abstention (Out-of-Scope & Retrieval-Miss) chỉ trong 1 lượt sinh duy nhất trên Colab.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, INDEX_DIR, KB_PATH
from src.common.io_utils import load_jsonl, setup_logging, write_jsonl
from src.common.text_utils import canonical_law_name
from src.retrieval.retriever import HybridRetriever
from src.training.prompt_templates import build_raft_messages

DEFAULT_ABSTENTION_CSV = BASE_DIR / "data" / "human_review" / "abstention_template.csv"
DEFAULT_EVAL_DIR = BASE_DIR / "data" / "eval"
DEFAULT_OUTPUT_PATH = DEFAULT_EVAL_DIR / "eval_inputs.jsonl"
DEFAULT_STATS_PATH = DEFAULT_EVAL_DIR / "eval_inputs_stats.json"

# Giữ nguyên ngân sách ngữ cảnh đồng bộ 100% với Stage 7 (`src/training/pack_raft.py`)
MAX_DOC_CHARS = 2500
MAX_CONTEXT_CHARS = 8800


def compute_uniform_doc_caps(docs: list[dict], max_doc_chars: int = MAX_DOC_CHARS, max_context_chars: int = MAX_CONTEXT_CHARS) -> list[int]:
    """Tính ngưỡng ký tự đồng đều theo đúng quy tắc Format-Agnostic của Stage 7."""
    caps = [max_doc_chars] * len(docs)
    total_chars = sum(min(len(str(d.get("raw_text") or "")), max_doc_chars) for d in docs)
    if total_chars <= max_context_chars or not docs:
        return caps
    # Thu hẹp đồng đều để tổng độ dài nằm gọn trong max_context_chars
    even_cap = max(700, max_context_chars // len(docs))
    return [min(max_doc_chars, even_cap)] * len(docs)


def load_aligned_embeddings(
    emb_path: Path,
    ids_path: Path,
    expected_qa_ids: list[str],
    logger,
) -> np.ndarray:
    """Nạp ma trận embedding và kiểm tra khớp tuyệt đối 1-1 với danh sách `qa_id`."""
    if not emb_path.exists():
        raise FileNotFoundError(f"Khong tim thay embedding: {emb_path}")
    mat = np.asarray(np.load(emb_path), dtype=np.float32)
    if mat.shape[0] != len(expected_qa_ids):
        raise ValueError(
            f"Lech so luong embedding tai {emb_path.name}: {mat.shape[0]} vs {len(expected_qa_ids)}"
        )
    if ids_path.exists():
        saved_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if saved_ids != expected_qa_ids:
            # Ánh xạ lại theo qa_id nếu thứ tự khác nhưng tập hợp khớp
            id_to_idx = {qid: i for i, qid in enumerate(saved_ids)}
            if set(expected_qa_ids) != set(saved_ids):
                raise ValueError(f"Tap `qa_id` trong {ids_path.name} khong khop dataset!")
            logger.warning("Thu tu `qa_id` trong %s khac dataset; tu dong sap xep lai.", ids_path.name)
            mat = np.stack([mat[id_to_idx[qid]] for qid in expected_qa_ids], axis=0)
    return mat


def get_evidence_ids(row: dict) -> list[str]:
    ev = row.get("evidence_chunk_ids")
    if isinstance(ev, list) and ev:
        return [str(x) for x in ev if str(x).strip()]
    cid = str(row.get("chunk_id") or "").strip()
    return [cid] if cid else []


def classify_retrieval_status(evidence_ids: list[str], retrieved_ids: list[str]) -> tuple[str, list[int]]:
    """Phân loại trạng thái truy xuất: `full_hit`, `partial_hit`, hoặc `miss`."""
    ret_map = {cid: rank for rank, cid in enumerate(retrieved_ids, start=1)}
    hit_positions = sorted(ret_map[eid] for eid in evidence_ids if eid in ret_map)
    if not evidence_ids:
        return "out_of_scope", []
    if len(hit_positions) == len(evidence_ids):
        return "full_hit", hit_positions
    if hit_positions:
        return "partial_hit", hit_positions
    return "miss", []


def pack_split(
    *,
    split_name: str,
    rows: list[dict],
    retriever: HybridRetriever,
    kb_map: dict[str, dict],
    query_embeddings: Optional[np.ndarray],
    question_field: str = "question",
    top_k: int = 5,
    candidate_k: int = 10,
    rrf_k: int = 60,
    mode: str = "hybrid",
    expand_siblings: bool = False,
    max_total_docs: int = 8,
) -> list[dict]:
    """Truy xuất Top-K (có tùy chọn Sibling-Clause Expansion) và đóng gói prompt chuẩn RAFT cho 1 lát cắt."""
    packed: list[dict] = []
    for idx, row in enumerate(rows):
        q_text = str(row.get(question_field) or row.get("question") or "").strip()
        if not q_text:
            continue
        q_emb = query_embeddings[idx] if query_embeddings is not None else None
        hits = retriever.search(
            q_text,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            mode=mode,  # type: ignore[arg-type]
            query_embedding=q_emb,
            expand_siblings=expand_siblings,
            max_total_docs=max_total_docs,
        )
        # Bổ sung đầy đủ metadata từ `legal_kb.jsonl` và chuẩn hóa `law_name` có dấu (khớp 100% Stage 7)
        context_docs: list[dict] = []
        retrieved_ids: list[str] = []
        for h in hits:
            cid = str(h["chunk_id"])
            retrieved_ids.append(cid)
            raw_doc = dict(kb_map.get(cid, h))
            raw_doc["law_name"] = canonical_law_name(raw_doc.get("so_hieu"), raw_doc.get("law_name"))
            context_docs.append(raw_doc)

        evidence_ids = get_evidence_ids(row)
        ret_status, oracle_positions = classify_retrieval_status(evidence_ids, retrieved_ids)

        caps = compute_uniform_doc_caps(context_docs)
        messages, trunc_cnt = build_raft_messages(
            question=q_text,
            context_docs=context_docs,
            answer=None,
            include_penalty_metadata=True,
            per_doc_max_chars=caps,
        )

        # Lấy danh sách Điều & Số hiệu vàng từ từng evidence_chunk_id (chính xác 100% cho cả Multi-Hop)
        gold_evidences = []
        for eid in evidence_ids:
            doc = kb_map.get(eid)
            if doc:
                gold_evidences.append(
                    {
                        "chunk_id": eid,
                        "law_name": canonical_law_name(doc.get("so_hieu"), doc.get("law_name")),
                        "so_hieu": str(doc.get("so_hieu") or ""),
                        "dieu_so": str(doc.get("dieu_so") or ""),
                        "khoan_so": str(doc.get("khoan_so") or ""),
                        "article_number": str(doc.get("article_number") or ""),
                        "fine_range": str(doc.get("fine_range") or ""),
                        "prison_range": str(doc.get("prison_range") or ""),
                    }
                )

        eval_id = f"{split_name}__{row['qa_id']}"
        packed.append(
            {
                "eval_id": eval_id,
                "split": split_name,
                "qa_id": str(row["qa_id"]),
                "question": q_text,
                "question_type": str(row.get("question_type") or "unknown"),
                "hop_type": str(row.get("hop_type") or ("multi_hop" if len(evidence_ids) > 1 else "single_hop")),
                "linh_vuc": str(row.get("linh_vuc") or ""),
                "gold_answer": str(row.get("answer") or ""),
                "short_answer": str(row.get("short_answer") or ""),
                "evidence_chunk_ids": evidence_ids,
                "gold_evidences": gold_evidences,
                "retrieved_chunk_ids": retrieved_ids,
                "retrieval_mode": mode,
                "retrieval_status": ret_status,
                "oracle_positions": oracle_positions,
                "truncated_docs": trunc_cnt,
                "prompt_chars": sum(len(m["content"]) for m in messages),
                "article_in_train_v3": row.get("article_in_train_v3"),
                "messages": messages,
            }
        )
    return packed


def load_abstention_rows(csv_path: Path) -> list[dict]:
    """Đọc tập câu hỏi ngoài phạm vi 11 bộ luật từ `abstention_template.csv`."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Khong tim thay file abstention: {csv_path}")
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            q = str(rec.get("your_out_of_scope_question") or "").strip()
            if not q:
                continue
            rows.append(
                {
                    "qa_id": str(rec.get("abs_id") or f"ABS_{len(rows) + 1:02d}").strip(),
                    "question": q,
                    "question_type": "out_of_scope",
                    "hop_type": "out_of_scope",
                    "linh_vuc": str(rec.get("out_of_scope_domain") or "out_of_scope").strip(),
                    "answer": "",
                    "short_answer": "ABSTAIN",
                    "evidence_chunk_ids": [],
                }
            )
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 8A / v3 Stage 4: Đóng gói eval_inputs trên CPU")
    parser.add_argument("--suite", choices=["v21", "v3"], default="v21", help="v21 = 5 lát cắt Stage 8; v3 = 9 lát cắt Ablation v3 Stage 4")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--v3-dir", type=Path, default=DATASET_DIR / "v3")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--kb-path", type=Path, default=KB_PATH)
    parser.add_argument("--abstention-csv", type=Path, default=DEFAULT_ABSTENTION_CSV)
    parser.add_argument("--abstention-embeddings", type=Path, default=None, help="Tùy chọn .npy nếu đã encode abstention bằng bge-m3")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--stats-output", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--skip-real-raw", action="store_true", help="Bỏ qua lát cắt test_real_raw nếu chỉ cần bản sạch")
    parser.add_argument("--bm25-fallback-new", action="store_true", help="Cho phép fallback sang BM25 cho các tập v3 mới khi chưa có embedding Colab")
    args = parser.parse_args(argv)

    if args.suite == "v3":
        args.output = args.output or (DEFAULT_EVAL_DIR / "eval_inputs_v3.jsonl")
        args.stats_output = args.stats_output or (DEFAULT_EVAL_DIR / "eval_inputs_v3_stats.json")
    else:
        args.output = args.output or DEFAULT_OUTPUT_PATH
        args.stats_output = args.stats_output or DEFAULT_STATS_PATH

    logger = setup_logging("stage8_prepare_eval")
    logger.info("Nap legal_kb (%s) & HybridRetriever (%s) [suite=%s]...", args.kb_path, args.index_dir, args.suite)
    kb_rows = load_jsonl(args.kb_path)
    kb_map = {str(r["chunk_id"]): r for r in kb_rows}
    retriever = HybridRetriever(index_dir=args.index_dir, load_encoder=False)

    all_packed: list[dict] = []
    # 1. Các lát cắt đóng băng v2.1 (luôn giữ nguyên 100% Top-5 cấu hình gốc)
    split_specs: list[tuple[str, Path, str, str, str, bool]] = [
        ("test", args.dataset_dir / "test.jsonl", "test_query_embeddings.npy", "test_qa_ids.json", "question", False),
        ("test_real_clean", args.dataset_dir / "test_real_queries.jsonl", "test_real_query_embeddings.npy", "test_real_qa_ids.json", "question", False),
        ("test_multihop", args.dataset_dir / "test_multihop.jsonl", "test_multihop_query_embeddings.npy", "test_multihop_qa_ids.json", "question", False),
    ]
    if not args.skip_real_raw:
        split_specs.insert(
            2,
            ("test_real_raw", args.dataset_dir / "test_real_queries.jsonl", "test_real_raw_query_embeddings.npy", "test_real_raw_qa_ids.json", "question_raw", False),
        )

    if args.suite == "v3":
        split_specs.extend(
            [
                ("test_real_public_v3", args.v3_dir / "test_real_public_v3.jsonl", "test_real_public_v3_query_embeddings.npy", "test_real_public_v3_qa_ids.json", "question", False),
                ("test_persona_scenario", args.v3_dir / "test_persona_scenario.jsonl", "test_persona_scenario_query_embeddings.npy", "test_persona_scenario_qa_ids.json", "question", False),
                ("test_broad_sanction", args.v3_dir / "test_broad_sanction.jsonl", "test_broad_sanction_query_embeddings.npy", "test_broad_sanction_qa_ids.json", "question", True),
                ("test_ood_external", args.v3_dir / "test_ood_external.jsonl", "test_ood_external_query_embeddings.npy", "test_ood_external_qa_ids.json", "question", False),
            ]
        )

    for split_name, ds_path, emb_name, ids_name, q_field, use_sib in split_specs:
        if not ds_path.exists():
            logger.warning("[%s] Bo qua vi chua ton tai: %s", split_name, ds_path)
            continue
        rows = load_jsonl(ds_path)
        if not rows:
            logger.info("[%s] Bo qua vi rong (0 mau).", split_name)
            continue
        qa_ids = [str(r["qa_id"]) for r in rows]
        emb_p = args.index_dir / emb_name
        if emb_p.exists():
            embs = load_aligned_embeddings(emb_p, args.index_dir / ids_name, qa_ids, logger)
            mode = "hybrid"
        elif args.bm25_fallback_new and split_name not in ("test", "test_real_clean", "test_real_raw", "test_multihop"):
            embs = None
            mode = "bm25"
            logger.warning("[%s] Chua co %s -> dung tam mode=bm25 (--bm25-fallback-new).", split_name, emb_name)
        else:
            raise FileNotFoundError(f"Khong tim thay embedding {emb_p}. Hay chay Colab encode & merge_v3_embeddings.py truoc!")

        packed = pack_split(
            split_name=split_name,
            rows=rows,
            retriever=retriever,
            kb_map=kb_map,
            query_embeddings=embs,
            question_field=q_field,
            top_k=args.top_k,
            mode=mode,
            expand_siblings=use_sib,
            max_total_docs=8,
        )
        all_packed.extend(packed)
        logger.info("[%s] Packed %d rows (mode=%s, expand_siblings=%s)", split_name, len(packed), mode, use_sib)

    # Lát cắt Abstention (30 câu v2.1 hoặc 100 câu v3.0)
    if args.suite == "v3":
        abs_v3_path = args.v3_dir / "test_abstention_v3.jsonl"
        abs_rows = load_jsonl(abs_v3_path)
        abs_emb_p = args.index_dir / "test_abstention_v3_query_embeddings.npy"
        abs_ids_p = args.index_dir / "test_abstention_v3_qa_ids.json"
        if abs_emb_p.exists():
            abs_embs = load_aligned_embeddings(abs_emb_p, abs_ids_p, [str(r["qa_id"]) for r in abs_rows], logger)
            abs_mode = "hybrid"
        else:
            abs_embs = None
            abs_mode = "bm25"
        packed_abs = pack_split(
            split_name="test_abstention_v3",
            rows=abs_rows,
            retriever=retriever,
            kb_map=kb_map,
            query_embeddings=abs_embs,
            question_field="question",
            top_k=args.top_k,
            mode=abs_mode,
        )
        all_packed.extend(packed_abs)
        logger.info("[test_abstention_v3] Packed %d rows (mode=%s)", len(packed_abs), abs_mode)
    else:
        abs_rows = load_abstention_rows(args.abstention_csv)
        if abs_rows:
            abs_embs = None
            abs_mode = "bm25"
            if args.abstention_embeddings and args.abstention_embeddings.exists():
                abs_embs = np.asarray(np.load(args.abstention_embeddings), dtype=np.float32)
                assert abs_embs.shape[0] == len(abs_rows), "So luong abstention_embeddings khong khop!"
                abs_mode = "hybrid"
            packed_abs = pack_split(
                split_name="test_abstention",
                rows=abs_rows,
                retriever=retriever,
                kb_map=kb_map,
                query_embeddings=abs_embs,
                question_field="question",
                top_k=args.top_k,
                mode=abs_mode,
            )
            all_packed.extend(packed_abs)
            logger.info("[test_abstention] Packed %d rows (mode=%s)", len(packed_abs), abs_mode)
        else:
            logger.warning("Khong co cau hoi nao trong %s!", args.abstention_csv)

    # Kiểm tra không trùng eval_id
    eval_ids = [r["eval_id"] for r in all_packed]
    assert len(eval_ids) == len(set(eval_ids)), "Phat hien trung eval_id!"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(all_packed, args.output)

    # Tổng hợp thống kê kiểm định
    by_split: dict[str, dict] = {}
    for r in all_packed:
        sp = r["split"]
        st = by_split.setdefault(
            sp,
            {
                "count": 0,
                "retrieval_status": {"full_hit": 0, "partial_hit": 0, "miss": 0, "out_of_scope": 0},
                "truncated_docs": 0,
                "max_prompt_chars": 0,
                "mean_prompt_chars": 0.0,
                "_sum_chars": 0,
            },
        )
        st["count"] += 1
        st["retrieval_status"][r["retrieval_status"]] += 1
        st["truncated_docs"] += int(r["truncated_docs"])
        st["max_prompt_chars"] = max(st["max_prompt_chars"], int(r["prompt_chars"]))
        st["_sum_chars"] += int(r["prompt_chars"])

    for st in by_split.values():
        st["mean_prompt_chars"] = round(st["_sum_chars"] / max(1, st["count"]), 1)
        del st["_sum_chars"]

    stats = {
        "total_eval_samples": len(all_packed),
        "output_file": str(args.output),
        "splits": by_split,
    }
    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    args.stats_output.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("HOAN THANH! Tong %d mau -> %s (stats -> %s)", len(all_packed), args.output, args.stats_output)
    for sp, st in by_split.items():
        rs = st["retrieval_status"]
        logger.info(
            "  %-16s | n=%3d | full_hit=%3d | partial=%2d | miss=%2d | oos=%2d | mean_chars=%.0f | max_chars=%d",
            sp,
            st["count"],
            rs["full_hit"],
            rs["partial_hit"],
            rs["miss"],
            rs["out_of_scope"],
            st["mean_prompt_chars"],
            st["max_prompt_chars"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
