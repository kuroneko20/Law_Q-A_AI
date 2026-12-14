"""
Pipeline II — Stage 7: Đóng gói dữ liệu huấn luyện chuẩn RAFT (100% CPU trên máy cá nhân).

Tham chiếu thiết kế: `docs/specs/stage7_raft_qlora_plan.md`
Cơ sở học thuật:
- RAFT (Zhang et al., UC Berkeley, arXiv:2403.10131): 1:4 Oracle:Distractor + xáo trộn vị trí.
- GRAB-RAG & PRISMRAG: Cân bằng 84% Oracle : 16% Abstention (loại sạch toàn bộ chunk cùng Điều luật)
  để triệt tiêu Answer Bias mà không gây Over-Refusal.
- Format-Agnostic RAFT (OpenReview 2025) & DISC-LawLLM:
  * Ngưỡng cắt distractor 2.500 ký tự + ưu tiên distractor <= 2.400 ký tự để triệt tiêu Spurious Gate.
  * Metadata Dropout 25% trên `train_raft` để ép mô hình đọc trực tiếp `raw_text`.
- Zero-Leakage Validation: Group Split 95/5 theo thành phần liên thông cấp Điều `(so_hieu, dieu_so)`
  ngay từ `train.jsonl` -> giữ đóng băng 100% cả 3 tập `test*` cho Stage 8.

Ví dụ sử dụng:
  # 1. Smoke-test nhanh trên 100 mẫu đầu (không ghi đè file chính thức):
  python src/training/pack_raft.py --limit 100 --dry-run

  # 2. Đóng gói toàn tập 6.243 mẫu -> `train_raft.jsonl` + `val_raft.jsonl` + `raft_stats.json`:
  python src/training/pack_raft.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import logging
from pathlib import Path
import random
import re
import sys
import time
from typing import Optional

import numpy as np

try:
    from src.common import DATASET_DIR, INDEX_DIR, load_jsonl, setup_logging, write_jsonl
    from src.retrieval.retriever import HybridRetriever
    from src.training.prompt_templates import (
        ABSTENTION_ANSWERS,
        RAFT_SYSTEM_PROMPT,
        build_raft_messages,
        format_single_context_block,
    )
except ImportError:
    _ROOT = str(Path(__file__).resolve().parents[2])
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from src.common import DATASET_DIR, INDEX_DIR, load_jsonl, setup_logging, write_jsonl  # type: ignore[no-redef]
    from src.retrieval.retriever import HybridRetriever  # type: ignore[no-redef]
    from src.training.prompt_templates import (  # type: ignore[no-redef]
        ABSTENTION_ANSWERS,
        RAFT_SYSTEM_PROMPT,
        build_raft_messages,
        format_single_context_block,
    )

IRAC_PATTERNS = (
    re.compile(r"\*\*Kết luận[^*]*:\*\*"),
    re.compile(r"\*\*Căn cứ pháp lý[^*]*:\*\*"),
    re.compile(r"\*\*Giải thích[^*]*:\*\*"),
)

# Các nguồn câu hỏi đời thực/khái quát cần bảo vệ luôn là Oracle để triệt tiêu Over-Refusal (v3 Stage 4)
PROTECTED_COLLOQUIAL_ORIGINS: frozenset[str] = frozenset(
    {
        "broad_sanction_v3",
        "public_community_tvpl",
        "forum_tvpl_deep",
        "persona_scenario_v3",
        "human_authored",
    }
)


def _row_evidence_ids(row: dict) -> list[str]:
    raw_ev = row.get("evidence_chunk_ids")
    if isinstance(raw_ev, list) and raw_ev:
        out = [str(x).strip() for x in raw_ev if str(x).strip()]
        if out:
            return out
    return [str(row["chunk_id"]).strip()]


def _row_articles(row: dict, doc_by_id: dict[str, dict]) -> set[tuple[str, str]]:
    arts: set[tuple[str, str]] = set()
    for cid in _row_evidence_ids(row):
        doc = doc_by_id.get(cid)
        if doc is not None:
            arts.add((str(doc.get("so_hieu") or ""), str(doc.get("dieu_so") or "")))
    if not arts:
        arts.add((str(row.get("so_hieu") or ""), str(row.get("dieu_so") or "")))
    return arts


def group_split_train_val(
    rows: list[dict],
    doc_by_id: dict[str, dict],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """
    Chia 95/5 (`train_raft` / `val_raft`) theo thành phần liên thông của các Điều `(so_hieu, dieu_so)`
    (Union-Find cho cả mẫu multi-hop nối 2 Điều) và phân tầng theo `linh_vuc` -> 0% rò rỉ Điều.
    Trả về `(train_indices, val_indices)` là chỉ số gốc trong `rows` để ánh xạ 1-1 với `embeddings`.
    """
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(x: tuple[str, str]) -> tuple[str, str]:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    row_arts_list: list[list[tuple[str, str]]] = []
    for r in rows:
        arts = sorted(_row_articles(r, doc_by_id))
        row_arts_list.append(arts)
        for a in arts:
            parent.setdefault(a, a)
        for b in arts[1:]:
            union(arts[0], b)

    comp_to_indices: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, arts in enumerate(row_arts_list):
        root_art = find(arts[0])
        comp_to_indices[root_art].append(idx)

    # Phân nhóm thành phần liên thông theo lĩnh vực chiếm đa số để chia val đều 4 lĩnh vực
    domain_comps: dict[str, list[tuple[tuple[str, str], list[int]]]] = defaultdict(list)
    for comp_key, idxs in sorted(comp_to_indices.items()):
        dom = Counter(str(rows[i].get("linh_vuc") or "unknown") for i in idxs).most_common(1)[0][0]
        domain_comps[dom].append((comp_key, idxs))

    rng = random.Random(seed)
    val_indices: list[int] = []
    train_indices: list[int] = []

    for dom in sorted(domain_comps.keys()):
        comps = domain_comps[dom]
        rng.shuffle(comps)
        dom_total = sum(len(idxs) for _, idxs in comps)
        target_val = max(1, round(dom_total * val_ratio)) if val_ratio > 0 else 0

        # Đưa thành phần có chứa multi-hop lên tỷ lệ đại diện để val cũng có multi-hop
        mh_comps = [c for c in comps if any(rows[i].get("hop_type") == "multi_hop" for i in c[1])]
        sh_comps = [c for c in comps if c not in mh_comps]
        ordered = []
        if mh_comps and target_val > 0:
            ordered.append(mh_comps[0])
            ordered.extend(sh_comps)
            ordered.extend(mh_comps[1:])
        else:
            ordered = comps

        cur_val = 0
        for _, idxs in ordered:
            if cur_val < target_val and (cur_val + len(idxs) <= target_val + 8 or cur_val == 0):
                val_indices.extend(idxs)
                cur_val += len(idxs)
            else:
                train_indices.extend(idxs)

    train_indices.sort()
    val_indices.sort()
    return train_indices, val_indices


def select_abstention_indices(
    rows: list[dict],
    split_indices: list[int],
    doc_by_id: dict[str, dict],
    *,
    abstention_ratio: float,
    seed: int,
    protect_colloquial: bool = False,
) -> set[int]:
    """
    Chọn danh sách chỉ số mẫu làm Abstention có bảo vệ độ phủ Điều:
    - Phân tầng đều theo 4 lĩnh vực (`linh_vuc`).
    - Ưu tiên chọn trên các Điều có >= 2 câu hỏi trong split để 100% Điều giữ >= 1 mẫu Oracle thật.
    - Nếu `protect_colloquial=True`, bỏ qua các mẫu khẩu ngữ/tình huống thực tế để phá shortcut Over-Refusal.
    """
    if abstention_ratio <= 0.0 or not split_indices:
        return set()

    rng = random.Random(seed)
    art_remaining: Counter[tuple[str, str]] = Counter()
    for idx in split_indices:
        for art in _row_articles(rows[idx], doc_by_id):
            art_remaining[art] += 1

    by_domain: dict[str, list[int]] = defaultdict(list)
    for idx in split_indices:
        by_domain[str(rows[idx].get("linh_vuc") or "unknown")].append(idx)

    selected: set[int] = set()
    for dom in sorted(by_domain.keys()):
        dom_idxs = list(by_domain[dom])
        rng.shuffle(dom_idxs)
        target = round(len(dom_idxs) * abstention_ratio)
        if target <= 0:
            continue

        chosen_dom = 0
        # Vòng 1: chỉ lấy những mẫu không thuộc nhóm khẩu ngữ được bảo vệ & mọi Điều còn >= 2 mẫu Oracle
        for idx in dom_idxs:
            if chosen_dom >= target:
                break
            if protect_colloquial and str(rows[idx].get("query_origin") or "") in PROTECTED_COLLOQUIAL_ORIGINS:
                continue
            arts = _row_articles(rows[idx], doc_by_id)
            if all(art_remaining[a] >= 2 for a in arts):
                selected.add(idx)
                for a in arts:
                    art_remaining[a] -= 1
                chosen_dom += 1

        # Vòng 2 (fallback chỉ chạy khi split cực nhỏ như --limit 100): bù thêm nếu chưa đủ target
        if chosen_dom < target:
            for idx in dom_idxs:
                if chosen_dom >= target:
                    break
                if idx in selected:
                    continue
                if protect_colloquial and str(rows[idx].get("query_origin") or "") in PROTECTED_COLLOQUIAL_ORIGINS:
                    continue
                selected.add(idx)
                chosen_dom += 1

    return selected


def apply_context_budget(
    oracle_docs: list[dict],
    distractor_docs: list[dict],
    *,
    include_penalty_metadata: bool,
    max_distractor_chars: int,
    max_context_chars: int,
) -> tuple[list[dict], list[bool], list[Optional[int]]]:
    """
    Áp dụng Format-Agnostic Context Budget:
    - Ưu tiên giữ nguyên 100% chunk Oracle (`cap = None`), chỉ thu đều nếu riêng nhóm Oracle >= 5 chunks vượt trần `max_context_chars + 400`.
    - Giới hạn mỗi chunk distractor tối đa `max_distractor_chars` (mặc định 2.500 ký tự).
    - Nếu tổng ký tự khối ngữ cảnh vẫn vượt `max_context_chars` (8.800), bỏ dần distractor hạng thấp nhất.
    """
    active_distractors = list(distractor_docs)
    oracle_caps: list[Optional[int]] = [None] * len(oracle_docs)

    def _estimate_oracle_chars(o_caps: list[Optional[int]]) -> int:
        tot = 0
        for idx, d in enumerate(oracle_docs, start=1):
            blk, _ = format_single_context_block(
                d, idx, include_penalty_metadata=include_penalty_metadata, max_raw_chars=o_caps[idx - 1]
            )
            tot += len(blk) + 2
        return tot

    if oracle_docs and _estimate_oracle_chars(oracle_caps) > max_context_chars + 400:
        even_cap = max(900, (max_context_chars + 400) // len(oracle_docs))
        oracle_caps = [even_cap] * len(oracle_docs)

    def _estimate_total_chars(dists: list[dict]) -> int:
        total = _estimate_oracle_chars(oracle_caps)
        pos = len(oracle_docs) + 1
        for d in dists:
            blk, _ = format_single_context_block(
                d,
                pos,
                include_penalty_metadata=include_penalty_metadata,
                max_raw_chars=max_distractor_chars,
            )
            total += len(blk) + 2
            pos += 1
        return total

    # Giữ ít nhất 1 distractor cho mẫu Abstention (trường hợp không có Oracle)
    min_distractors = 1 if not oracle_docs else 0
    while len(active_distractors) > min_distractors and _estimate_total_chars(active_distractors) > max_context_chars:
        active_distractors.pop()

    docs = list(oracle_docs) + active_distractors
    is_oracle_flags = [True] * len(oracle_docs) + [False] * len(active_distractors)
    caps: list[Optional[int]] = oracle_caps + [max_distractor_chars] * len(active_distractors)
    return docs, is_oracle_flags, caps


def pick_hard_negatives(
    hits: list[dict],
    *,
    need: int,
    exclude_chunk_ids: set[str],
    exclude_articles: Optional[set[tuple[str, str]]],
    prefer_max_chars: int,
    doc_by_id: dict[str, dict],
    fallback_pool: list[dict],
    rng: random.Random,
) -> list[dict]:
    """
    Chọn `need` hard negatives từ danh sách Hybrid RRF hits:
    - Ưu tiên ứng viên có `len(raw_text) <= prefer_max_chars` (2.400) để tránh cắt chữ gây Spurious Gate.
    - Với mẫu Abstention (`exclude_articles != None`): loại toàn bộ chunk cùng Điều luật với Oracle.
    """
    short_cands: list[dict] = []
    long_cands: list[dict] = []
    seen: set[str] = set()

    for h in hits:
        cid = str(h["chunk_id"])
        if cid in exclude_chunk_ids or cid in seen:
            continue
        art = (str(h.get("so_hieu") or ""), str(h.get("dieu_so") or ""))
        if exclude_articles is not None and art in exclude_articles:
            continue
        doc = doc_by_id.get(cid, h)
        seen.add(cid)
        if len(str(doc.get("raw_text") or "")) <= prefer_max_chars:
            short_cands.append(doc)
        else:
            long_cands.append(doc)

    chosen = (short_cands + long_cands)[:need]

    # Fallback cực hiếm nếu Top-25 bị lọc sạch (ví dụ 1 Điều có >20 Khoản)
    if len(chosen) < need:
        for _ in range(200):
            if len(chosen) >= need:
                break
            cand = rng.choice(fallback_pool)
            cid = str(cand["chunk_id"])
            if cid in exclude_chunk_ids or cid in seen:
                continue
            art = (str(cand.get("so_hieu") or ""), str(cand.get("dieu_so") or ""))
            if exclude_articles is not None and art in exclude_articles:
                continue
            if len(str(cand.get("raw_text") or "")) > prefer_max_chars:
                continue
            seen.add(cid)
            chosen.append(cand)

    return chosen


def pack_split(
    split_name: str,
    rows: list[dict],
    split_indices: list[int],
    embeddings: np.ndarray,
    retriever: HybridRetriever,
    doc_by_id: dict[str, dict],
    *,
    abstention_indices: set[int],
    context_k: int,
    candidate_k: int,
    prefer_max_distractor_chars: int,
    max_distractor_chars: int,
    max_context_chars: int,
    metadata_dropout: float,
    seed: int,
    logger: logging.Logger,
) -> tuple[list[dict], dict]:
    """Đóng gói 1 split (`train_raft` hoặc `val_raft`) kèm thống kê kiểm định chi tiết."""
    rng = random.Random(seed)
    packed_rows: list[dict] = []

    raft_type_cnt: Counter[str] = Counter()
    oracle_pos_cnt: Counter[int] = Counter()
    doc_count_cnt: Counter[int] = Counter()
    context_chars_list: list[int] = []
    total_chars_list: list[int] = []
    truncated_docs_total = 0
    total_docs_packed = 0
    meta_dropped_cnt = 0

    t0 = time.perf_counter()
    for step, idx in enumerate(split_indices, start=1):
        row = rows[idx]
        q_text = str(row["question"]).strip()
        q_vec = embeddings[idx]
        ev_ids = _row_evidence_ids(row)
        ev_set = set(ev_ids)
        oracle_arts = _row_articles(row, doc_by_id)
        is_abstention = idx in abstention_indices

        hits = retriever.search(
            q_text,
            top_k=candidate_k,
            candidate_k=candidate_k,
            mode="hybrid",
            query_embedding=q_vec,
        )

        include_meta = (rng.random() >= metadata_dropout) if metadata_dropout > 0.0 else True
        if not include_meta:
            meta_dropped_cnt += 1

        if is_abstention:
            oracle_docs: list[dict] = []
            distractors = pick_hard_negatives(
                hits,
                need=context_k,
                exclude_chunk_ids=ev_set,
                exclude_articles=oracle_arts,
                prefer_max_chars=prefer_max_distractor_chars,
                doc_by_id=doc_by_id,
                fallback_pool=retriever.docstore,
                rng=rng,
            )
            answer_text = rng.choice(ABSTENTION_ANSWERS)
            raft_type = "abstention"
        else:
            oracle_docs = [doc_by_id[cid] for cid in ev_ids]
            is_broad = str(row.get("question_type") or "") == "broad_sanction_inquiry"
            need_dist = max(1, context_k - len(oracle_docs)) if is_broad else max(0, context_k - len(oracle_docs))
            distractors = pick_hard_negatives(
                hits,
                need=need_dist,
                exclude_chunk_ids=ev_set,
                exclude_articles=None,
                prefer_max_chars=prefer_max_distractor_chars,
                doc_by_id=doc_by_id,
                fallback_pool=retriever.docstore,
                rng=rng,
            )
            answer_text = str(row["answer"]).strip()
            if is_broad:
                raft_type = "oracle_broad_sanction"
            elif len(oracle_docs) >= 2:
                raft_type = "oracle_multihop"
            else:
                raft_type = "oracle_single"

        docs, is_oracle_flags, caps = apply_context_budget(
            oracle_docs,
            distractors,
            include_penalty_metadata=include_meta,
            max_distractor_chars=max_distractor_chars,
            max_context_chars=max_context_chars,
        )

        # Xáo trộn ngẫu nhiên vị trí 1..K để chống thiên kiến vị trí (Lost-in-the-Middle)
        order = list(range(len(docs)))
        rng.shuffle(order)
        shuffled_docs = [docs[i] for i in order]
        shuffled_flags = [is_oracle_flags[i] for i in order]
        shuffled_caps = [caps[i] for i in order]

        oracle_positions = [pos + 1 for pos, flag in enumerate(shuffled_flags) if flag]
        messages, trunc_cnt = build_raft_messages(
            q_text,
            shuffled_docs,
            answer=answer_text,
            include_penalty_metadata=include_meta,
            per_doc_max_chars=shuffled_caps,
        )

        user_chars = len(messages[1]["content"])
        total_chars = len(RAFT_SYSTEM_PROMPT) + user_chars + len(messages[2]["content"])

        raft_type_cnt[raft_type] += 1
        doc_count_cnt[len(shuffled_docs)] += 1
        for p in oracle_positions:
            oracle_pos_cnt[p] += 1
        context_chars_list.append(user_chars)
        total_chars_list.append(total_chars)
        truncated_docs_total += trunc_cnt
        total_docs_packed += len(shuffled_docs)

        packed_rows.append(
            {
                "qa_id": str(row["qa_id"]),
                "raft_type": raft_type,
                "hop_type": str(row.get("hop_type") or ("multi_hop" if len(ev_ids) >= 2 else "single_hop")),
                "linh_vuc": str(row.get("linh_vuc") or ""),
                "question_type": str(row.get("question_type") or ""),
                "query_origin": str(row.get("query_origin") or "synthetic"),
                "surface_noise_applied": bool(row.get("surface_noise_applied", False)),
                "include_penalty_metadata": include_meta,
                "evidence_chunk_ids": ev_ids,
                "oracle_positions": oracle_positions,
                "context_chunk_ids": [str(d["chunk_id"]) for d in shuffled_docs],
                "context_chars": user_chars,
                "total_chars": total_chars,
                "messages": messages,
            }
        )

        if step % 1000 == 0 or step == len(split_indices):
            elapsed = time.perf_counter() - t0
            logger.info(
                "[%s] %d/%d mau (%.1fs | %.1f ms/mau)",
                split_name,
                step,
                len(split_indices),
                elapsed,
                elapsed * 1000.0 / step,
            )

    c_arr = np.asarray(context_chars_list, dtype=np.int64)
    t_arr = np.asarray(total_chars_list, dtype=np.int64)
    # Ước lượng thận trọng cho tiếng Việt trên tokenizer Qwen2.5 (~2.5 ký tự / token)
    est_tokens_arr = np.ceil(t_arr / 2.5).astype(np.int64)

    stats = {
        "num_samples": len(packed_rows),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "raft_type_counts": dict(sorted(raft_type_cnt.items())),
        "abstention_pct": round(100.0 * raft_type_cnt["abstention"] / max(1, len(packed_rows)), 2),
        "metadata_dropout_pct": round(100.0 * meta_dropped_cnt / max(1, len(packed_rows)), 2),
        "context_doc_count_dist": {str(k): v for k, v in sorted(doc_count_cnt.items())},
        "oracle_position_dist": {str(k): v for k, v in sorted(oracle_pos_cnt.items())},
        "truncated_docs_count": truncated_docs_total,
        "truncated_docs_pct": round(100.0 * truncated_docs_total / max(1, total_docs_packed), 4),
        "context_chars": {
            "p50": int(np.percentile(c_arr, 50)),
            "p95": int(np.percentile(c_arr, 95)),
            "p99": int(np.percentile(c_arr, 99)),
            "max": int(c_arr.max()),
        },
        "total_chars": {
            "p50": int(np.percentile(t_arr, 50)),
            "p95": int(np.percentile(t_arr, 95)),
            "p99": int(np.percentile(t_arr, 99)),
            "max": int(t_arr.max()),
        },
        "estimated_qwen_tokens_conservative": {
            "p50": int(np.percentile(est_tokens_arr, 50)),
            "p95": int(np.percentile(est_tokens_arr, 95)),
            "p99": int(np.percentile(est_tokens_arr, 99)),
            "max": int(est_tokens_arr.max()),
            "pct_under_4096": round(100.0 * float(np.mean(est_tokens_arr <= 4096)), 2),
        },
    }
    return packed_rows, stats


def validate_packed_splits(
    train_packed: list[dict],
    val_packed: list[dict],
    doc_by_id: dict[str, dict],
) -> None:
    """Xác thực toàn vẹn sau khi đóng gói RAFT: 0% leakage, 0% same-article abstention, 100% IRAC."""

    def _collect_ev_arts(items: list[dict]) -> set[tuple[str, str]]:
        out: set[tuple[str, str]] = set()
        for r in items:
            for cid in r["evidence_chunk_ids"]:
                d = doc_by_id[cid]
                out.add((str(d.get("so_hieu") or ""), str(d.get("dieu_so") or "")))
        return out

    tr_arts = _collect_ev_arts(train_packed)
    va_arts = _collect_ev_arts(val_packed)
    leak = tr_arts & va_arts
    if leak:
        raise ValueError(f"Phat hien ro ri {len(leak)} Dieu giua train_raft va val_raft!")

    for split_name, items in (("train_raft", train_packed), ("val_raft", val_packed)):
        for r in items:
            ans = r["messages"][2]["content"]
            if not all(pat.search(ans) for pat in IRAC_PATTERNS):
                raise ValueError(f"{split_name}: mau `{r['qa_id']}` thieu bo cuc 3 phan IRAC.")

            ctx_set = set(r["context_chunk_ids"])
            ev_set = set(r["evidence_chunk_ids"])
            if r["raft_type"] == "abstention":
                ev_arts = {
                    (str(doc_by_id[c]["so_hieu"]), str(doc_by_id[c]["dieu_so"])) for c in ev_set
                }
                ctx_arts = {
                    (str(doc_by_id[c]["so_hieu"]), str(doc_by_id[c]["dieu_so"])) for c in ctx_set
                }
                if ev_arts & ctx_arts:
                    raise ValueError(
                        f"{split_name}: mau Abstention `{r['qa_id']}` chua chunk cung Dieu voi Oracle!"
                    )
                if r["oracle_positions"]:
                    raise ValueError(f"{split_name}: mau Abstention `{r['qa_id']}` van co oracle_positions.")
            else:
                if not ev_set.issubset(ctx_set):
                    raise ValueError(
                        f"{split_name}: mau Oracle `{r['qa_id']}` bi thieu evidence_chunk_ids trong context!"
                    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7 / v3 Stage 4: Dong goi du lieu huan luyen RAFT (CPU local)")
    p.add_argument("--preset", choices=["v21", "v3"], default="v21", help="Chon cau hinh mac dinh cho v2.1 hoac v3.0 (10%% Abstention)")
    p.add_argument("--train-file", type=Path, default=None, help="Tap train JSONL")
    p.add_argument("--index-dir", type=Path, default=INDEX_DIR, help="Thu muc chi muc Stage 6 (data/index)")
    p.add_argument("--train-embeddings", type=Path, default=None, help="File .npy embeddings cua tap train")
    p.add_argument("--out-train", type=Path, default=None)
    p.add_argument("--out-val", type=Path, default=None)
    p.add_argument("--out-stats", type=Path, default=None)
    p.add_argument("--val-ratio", type=float, default=0.05, help="Ty le tach val_raft theo cap Dieu (mac dinh: 0.05)")
    p.add_argument("--oracle-ratio", type=float, default=None, help="Ty le mau co Oracle (v21=0.84, v3=0.90)")
    p.add_argument("--protect-colloquial-oracle", action="store_true", help="Khong chon mau khau ngu/tinh huong lam Abstention")
    p.add_argument("--context-k", type=int, default=5, help="So tai lieu ngu canh moi mau (mac dinh: 5)")
    p.add_argument("--candidate-k", type=int, default=25, help="So ung vien Hybrid RRF dao hard negatives (mac dinh: 25)")
    p.add_argument("--prefer-max-distractor-chars", type=int, default=2400)
    p.add_argument("--max-distractor-chars", type=int, default=2500)
    p.add_argument("--max-context-chars", type=int, default=8800)
    p.add_argument("--metadata-dropout", type=float, default=0.25, help="Ty le an dong che tai trich xuat tren train_raft")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="Chi chay thu N mau dau (0 = toan tap)")
    p.add_argument("--dry-run", action="store_true", help="Chay kiem thu nhung khong ghi file dau ra")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    if args.preset == "v3":
        v3_dir = DATASET_DIR / "v3"
        args.train_file = args.train_file or (v3_dir / "train_v3.jsonl")
        args.train_embeddings = args.train_embeddings or (INDEX_DIR / "train_v3_query_embeddings.npy")
        args.out_train = args.out_train or (v3_dir / "train_raft_v3.jsonl")
        args.out_val = args.out_val or (v3_dir / "val_raft_v3.jsonl")
        args.out_stats = args.out_stats or (v3_dir / "raft_stats_v3.json")
        args.oracle_ratio = 0.90 if args.oracle_ratio is None else args.oracle_ratio
        args.protect_colloquial_oracle = True
    else:
        args.train_file = args.train_file or (DATASET_DIR / "train.jsonl")
        args.train_embeddings = args.train_embeddings or (INDEX_DIR / "train_query_embeddings.npy")
        args.out_train = args.out_train or (DATASET_DIR / "train_raft.jsonl")
        args.out_val = args.out_val or (DATASET_DIR / "val_raft.jsonl")
        args.out_stats = args.out_stats or (DATASET_DIR / "raft_stats.json")
        args.oracle_ratio = 0.84 if args.oracle_ratio is None else args.oracle_ratio
    return args


def main() -> int:
    args = parse_args()
    logger = setup_logging("pack_raft", verbose=args.verbose)

    if not (0.5 <= args.oracle_ratio <= 1.0):
        raise ValueError("--oracle-ratio phai nam trong [0.5, 1.0].")
    abstention_ratio = round(1.0 - args.oracle_ratio, 4)

    train_rows = load_jsonl(args.train_file)
    embeddings = np.load(args.train_embeddings)

    emb_name = args.train_embeddings.name
    qa_ids_cand = args.train_embeddings.with_name(emb_name.replace("_query_embeddings.npy", "_qa_ids.json"))
    qa_ids_path = qa_ids_cand if qa_ids_cand.exists() else args.train_embeddings.with_name("train_qa_ids.json")
    if qa_ids_path.exists():
        emb_qids = json.loads(qa_ids_path.read_text(encoding="utf-8"))
        row_qids = [str(r["qa_id"]) for r in train_rows]
        if len(emb_qids) != len(row_qids) or any(a != b for a, b in zip(emb_qids, row_qids)):
            raise ValueError(
                f"Lech thu tu/so luong qa_id giua {qa_ids_path.name} ({len(emb_qids)}) va {args.train_file.name} ({len(row_qids)})."
            )
    elif len(embeddings) != len(train_rows):
        raise ValueError(
            f"So dong embeddings ({len(embeddings)}) khong khop {args.train_file.name} ({len(train_rows)})."
        )

    if args.limit > 0:
        train_rows = train_rows[: args.limit]
        embeddings = embeddings[: args.limit]
        logger.info("Che do --limit=%d mau (dry_run=%s)", len(train_rows), args.dry_run)

    retriever = HybridRetriever(index_dir=args.index_dir, load_encoder=False)
    if not (retriever.has_dense and retriever.has_bm25):
        raise RuntimeError("Can co ca FAISS (`faiss.index`) va BM25 (`bm25.pkl`) trong `data/index/`.")
    doc_by_id = {str(d["chunk_id"]): d for d in retriever.docstore}

    # 1. Group Split 95/5 theo thanh phan lien thong cap Dieu
    train_idxs, val_idxs = group_split_train_val(
        train_rows, doc_by_id, val_ratio=args.val_ratio, seed=args.seed
    )
    logger.info(
        "Group Split 95/5 cap Dieu: train_raft=%d mau | val_raft=%d mau (oracle=%.0f%%, abstention=%.0f%%)",
        len(train_idxs),
        len(val_idxs),
        args.oracle_ratio * 100,
        abstention_ratio * 100,
    )

    # 2. Chon tap mau Abstention co bao ve do phu Dieu
    train_abs = select_abstention_indices(
        train_rows,
        train_idxs,
        doc_by_id,
        abstention_ratio=abstention_ratio,
        seed=args.seed + 1,
        protect_colloquial=args.protect_colloquial_oracle,
    )
    val_abs = select_abstention_indices(
        train_rows,
        val_idxs,
        doc_by_id,
        abstention_ratio=abstention_ratio,
        seed=args.seed + 2,
        protect_colloquial=args.protect_colloquial_oracle,
    )

    # 3. Dong goi 2 tap train_raft & val_raft
    train_packed, train_stats = pack_split(
        "train_raft",
        train_rows,
        train_idxs,
        embeddings,
        retriever,
        doc_by_id,
        abstention_indices=train_abs,
        context_k=args.context_k,
        candidate_k=args.candidate_k,
        prefer_max_distractor_chars=args.prefer_max_distractor_chars,
        max_distractor_chars=args.max_distractor_chars,
        max_context_chars=args.max_context_chars,
        metadata_dropout=args.metadata_dropout,
        seed=args.seed + 10,
        logger=logger,
    )
    val_packed, val_stats = pack_split(
        "val_raft",
        train_rows,
        val_idxs,
        embeddings,
        retriever,
        doc_by_id,
        abstention_indices=val_abs,
        context_k=args.context_k,
        candidate_k=args.candidate_k,
        prefer_max_distractor_chars=args.prefer_max_distractor_chars,
        max_distractor_chars=args.max_distractor_chars,
        max_context_chars=args.max_context_chars,
        metadata_dropout=0.0,  # Val giu nguyen metadata khop suy luan production
        seed=args.seed + 20,
        logger=logger,
    )

    # 4. Xac thuc toan ven 100%
    validate_packed_splits(train_packed, val_packed, doc_by_id)

    # Thong ke do phu Dieu con giu >=1 mau Oracle trong train_raft
    train_total_arts = {a for i in train_idxs for a in _row_articles(train_rows[i], doc_by_id)}
    train_oracle_arts = {
        a
        for r in train_packed
        if r["raft_type"] != "abstention"
        for cid in r["evidence_chunk_ids"]
        for a in [(str(doc_by_id[cid]["so_hieu"]), str(doc_by_id[cid]["dieu_so"]))]
    }

    full_stats = {
        "stage": "pipeline2_stage7_raft_packing",
        "source_train_count": len(train_rows),
        "config": {
            "val_ratio": args.val_ratio,
            "oracle_ratio": args.oracle_ratio,
            "abstention_ratio": abstention_ratio,
            "context_k": args.context_k,
            "candidate_k": args.candidate_k,
            "prefer_max_distractor_chars": args.prefer_max_distractor_chars,
            "max_distractor_chars": args.max_distractor_chars,
            "max_context_chars": args.max_context_chars,
            "metadata_dropout_train": args.metadata_dropout,
            "seed": args.seed,
        },
        "integrity_checks": {
            "train_val_article_leakage": 0,
            "abstention_same_article_violations": 0,
            "irac_3part_compliance_pct": 100.0,
            "train_articles_total": len(train_total_arts),
            "train_articles_with_oracle": len(train_oracle_arts),
            "train_article_oracle_coverage_pct": round(
                100.0 * len(train_oracle_arts) / max(1, len(train_total_arts)), 2
            ),
        },
        "train_raft": train_stats,
        "val_raft": val_stats,
    }

    if args.dry_run:
        logger.info("[DRY-RUN PASS] Khong ghi file. Tom tat thong ke:\n%s", json.dumps(full_stats, ensure_ascii=False, indent=2))
        return 0

    write_jsonl(train_packed, args.out_train)
    write_jsonl(val_packed, args.out_val)
    args.out_stats.parent.mkdir(parents=True, exist_ok=True)
    args.out_stats.write_text(json.dumps(full_stats, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    logger.info(
        "=== HOAN TAT DONG GOI RAFT STAGE 7 ===\n"
        "  - train_raft.jsonl : %d mau (Abstention=%.2f%%, MetaDrop=%.2f%%, OracleCov=%.2f%%, Trunc=%.3f%%)\n"
        "  - val_raft.jsonl   : %d mau (Abstention=%.2f%%, 0%% leakage)\n"
        "  - raft_stats.json  : %s",
        len(train_packed),
        train_stats["abstention_pct"],
        train_stats["metadata_dropout_pct"],
        full_stats["integrity_checks"]["train_article_oracle_coverage_pct"],
        train_stats["truncated_docs_pct"],
        len(val_packed),
        val_stats["abstention_pct"],
        args.out_stats,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
