"""
Pipeline II — Stage 6: Bộ truy xuất Lai (Hybrid Retriever: FAISS Dense + BM25 Lexical + RRF k=60).

Dùng chung xuyên suốt cho:
- Stage 6: Kiểm định cổng Recall@5 >= 85% trên bộ test v2.1 (`test`, `test_real_queries`, `test_multihop`).
- Stage 7: Đào Hard-Negative Distractors cho đóng gói dữ liệu huấn luyện RAFT (`train_raft.jsonl`).
- Stage 8: Tầng truy xuất của hệ thống đánh giá (`src/eval/evaluate.py`) và Demo Web (`app.py`).

Ví dụ sử dụng:
  # 1. Truy vấn đơn lẻ:
  python src/retrieval/retriever.py --query "Lái ô tô vượt đèn đỏ phạt bao nhiêu tiền?"

  # 2. Đánh giá trọn bộ 4 lát cắt v2.1 (chỉ BM25 trên CPU, 0 tốn GPU):
  python src/retrieval/retriever.py --eval-v2-suite --modes bm25

  # 3. Đánh giá đầy đủ BM25 vs Dense vs Hybrid RRF trên trọn bộ v2.1 (sau khi tải zip từ Colab Pro):
  python src/retrieval/retriever.py --eval-v2-suite
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path
import pickle
import re
import time
from typing import Literal, Optional

import numpy as np

try:
    from src.retrieval.text_utils import (
        compute_chunk_ids_sha256,
        load_jsonl,
        tokenize_vietnamese_legal,
    )
except ImportError:
    from text_utils import (  # type: ignore[no-redef]
        compute_chunk_ids_sha256,
        load_jsonl,
        tokenize_vietnamese_legal,
    )

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_DIR = BASE_DIR / "data" / "index"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
RECALL_GATE_THRESHOLD = 0.85

SearchMode = Literal["hybrid", "dense", "bm25"]

BROAD_SANCTION_QUERY_RE = re.compile(
    r"(\bbị gì\b|\bbị sao\b|\bxử sao\b|\bxử lý (?:sao|thế nào|ra sao)\b|"
    r"\bphạt (?:gì|những gì|ra sao|thế nào)\b|\bbị phạt\b|\bhình phạt\b|"
    r"\bkhung hình phạt\b|\bchế tài\b|\bmức phạt\b|\bmức án\b|\bđi tù\b)",
    re.IGNORECASE,
)
SPECIFIC_CLAUSE_RE = re.compile(r"\bkhoản\s+\d+\b", re.IGNORECASE)


def is_broad_sanction_query(query: str) -> bool:
    """Nhận diện câu hỏi khái quát chế tài không chỉ định Khoản cụ thể (vd: 'giết người bị gì?')."""
    q = (query or "").strip()
    if not q or SPECIFIC_CLAUSE_RE.search(q):
        return False
    return bool(BROAD_SANCTION_QUERY_RE.search(q))


def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("hybrid_retriever")


class HybridRetriever:
    """
    Bộ truy xuất lai kết hợp:
    - Dense Search (`BAAI/bge-m3` + `FAISS IndexFlatIP`, fallback exact cosine qua `kb_embeddings.npy`).
    - Lexical Search (`BM25Okapi` + tokenizer pháp lý tiếng Việt).
    - Reciprocal Rank Fusion (`RRF`, mặc định `k = 60`, Top-10 FAISS + Top-10 BM25 -> Top-5).
    """

    def __init__(
        self,
        index_dir: Path | str = DEFAULT_INDEX_DIR,
        *,
        embedding_model: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 512,
        load_encoder: bool = False,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.device = device
        self.max_length = max_length
        self._encoder = None

        docstore_path = self.index_dir / "docstore.jsonl"
        if not docstore_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay `docstore.jsonl` trong {self.index_dir}. "
                "Hay chay `python src/retrieval/build_index.py` truoc."
            )

        self.docstore: list[dict] = load_jsonl(docstore_path)
        self.num_docs: int = len(self.docstore)
        self.chunk_id_to_idx: dict[str, int] = {
            r["chunk_id"]: idx for idx, r in enumerate(self.docstore)
        }
        self.article_to_indices: dict[tuple[str, str], list[int]] = defaultdict(list)
        for idx, r in enumerate(self.docstore):
            art_key = (str(r.get("so_hieu") or "").strip(), str(r.get("dieu_so") or "").strip())
            if art_key[0] and art_key[1]:
                self.article_to_indices[art_key].append(idx)
        expected_sha = compute_chunk_ids_sha256(r["chunk_id"] for r in self.docstore)

        meta_path = self.index_dir / "index_meta.json"
        self.meta: dict = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        )
        self.embedding_model_name: str = (
            embedding_model or self.meta.get("embedding_model") or DEFAULT_EMBEDDING_MODEL
        )

        # 1. Nạp BM25
        self.bm25 = None
        bm25_path = self.index_dir / "bm25.pkl"
        if bm25_path.exists():
            with bm25_path.open("rb") as f:
                bm25_payload = pickle.load(f)
            if isinstance(bm25_payload, dict) and "bm25" in bm25_payload:
                if bm25_payload.get("chunk_ids_sha256") and bm25_payload["chunk_ids_sha256"] != expected_sha:
                    raise ValueError("`bm25.pkl` bi lech thu tu chunk_id so voi `docstore.jsonl`.")
                self.bm25 = bm25_payload["bm25"]
            else:
                self.bm25 = bm25_payload

        # 2. Nạp FAISS (ưu tiên) hoặc ma trận embeddings L2-normalized (fallback exact cosine)
        self.faiss_index = None
        self.kb_embeddings: Optional[np.ndarray] = None
        faiss_path = self.index_dir / "faiss.index"
        npy_path = self.index_dir / "kb_embeddings.npy"

        if faiss_path.exists():
            try:
                import faiss

                idx_obj = faiss.read_index(str(faiss_path))
                if idx_obj.ntotal != self.num_docs:
                    raise ValueError(
                        f"`faiss.index` co {idx_obj.ntotal} vectors nhung docstore co {self.num_docs} ban ghi."
                    )
                self.faiss_index = idx_obj
            except ImportError:
                pass

        if self.faiss_index is None and npy_path.exists():
            mat = np.asarray(np.load(npy_path), dtype=np.float32)
            if mat.shape[0] != self.num_docs:
                raise ValueError(
                    f"`kb_embeddings.npy` co {mat.shape[0]} dong nhung docstore co {self.num_docs} ban ghi."
                )
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            self.kb_embeddings = np.ascontiguousarray(mat / norms, dtype=np.float32)

        if load_encoder:
            self._ensure_encoder()

    @property
    def has_dense(self) -> bool:
        return self.faiss_index is not None or self.kb_embeddings is not None

    @property
    def has_bm25(self) -> bool:
        return self.bm25 is not None

    def _ensure_encoder(self):
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Chua cai dat `sentence-transformers` de encode truy van moi. "
                    "Hay chay: pip install sentence-transformers"
                ) from exc
            self._encoder = SentenceTransformer(self.embedding_model_name, device=self.device)
            self._encoder.max_seq_length = self.max_length
        return self._encoder

    def encode_queries(self, queries: list[str], batch_size: int = 32) -> np.ndarray:
        """Encode danh sách câu hỏi và chuẩn hóa L2."""
        encoder = self._ensure_encoder()
        embs = encoder.encode(
            queries,
            batch_size=batch_size,
            show_progress_bar=len(queries) >= 50,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        mat = np.asarray(embs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return np.ascontiguousarray(mat / norms, dtype=np.float32)

    def _build_allowed_mask(
        self,
        linh_vuc: Optional[str] = None,
        so_hieu: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        if not linh_vuc and not so_hieu:
            return None
        lv_norm = linh_vuc.strip().lower() if linh_vuc else None
        sh_norm = so_hieu.strip().upper() if so_hieu else None
        mask = np.ones(self.num_docs, dtype=bool)
        for i, doc in enumerate(self.docstore):
            if lv_norm and str(doc.get("linh_vuc") or "").strip().lower() != lv_norm:
                mask[i] = False
                continue
            if sh_norm and str(doc.get("so_hieu") or "").strip().upper() != sh_norm:
                mask[i] = False
        return mask

    def _search_bm25(
        self,
        query: str,
        k: int,
        allowed_mask: Optional[np.ndarray] = None,
    ) -> list[tuple[int, float]]:
        if self.bm25 is None:
            raise RuntimeError("Chi muc BM25 chua duoc nap (`bm25.pkl` khong ton tai).")
        tokens = tokenize_vietnamese_legal(query)
        if not tokens:
            return []

        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        if allowed_mask is not None:
            scores = np.where(allowed_mask, scores, -np.inf)

        valid_k = min(k, self.num_docs)
        if valid_k <= 0:
            return []

        # Lấy top-k hiệu quả O(N) bằng argpartition thay vì sort toàn mảng
        if valid_k < self.num_docs:
            part_idx = np.argpartition(scores, -valid_k)[-valid_k:]
            top_idx = part_idx[np.argsort(scores[part_idx])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]

        results: list[tuple[int, float]] = []
        for idx in top_idx:
            sc = float(scores[idx])
            if not np.isfinite(sc) or sc <= 0.0:
                continue
            results.append((int(idx), sc))
        return results

    def _search_dense(
        self,
        query: str,
        k: int,
        allowed_mask: Optional[np.ndarray] = None,
        query_embedding: Optional[np.ndarray] = None,
    ) -> list[tuple[int, float]]:
        if not self.has_dense:
            raise RuntimeError(
                "Chi muc Dense chua san sang (thieu ca `faiss.index` va `kb_embeddings.npy`)."
            )

        if query_embedding is None:
            q_vec = self.encode_queries([query])[0]
        else:
            q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(q_vec))
            if norm > 0.0:
                q_vec = q_vec / norm

        valid_k = min(k, self.num_docs)
        if valid_k <= 0:
            return []

        if self.faiss_index is not None:
            # Nếu có filter metadata, over-fetch ứng viên rồi lọc theo mask
            fetch_k = self.num_docs if allowed_mask is not None else valid_k
            scores_2d, ids_2d = self.faiss_index.search(
                np.ascontiguousarray(q_vec.reshape(1, -1), dtype=np.float32),
                fetch_k,
            )
            results: list[tuple[int, float]] = []
            for doc_idx, sc in zip(ids_2d[0], scores_2d[0]):
                if doc_idx < 0:
                    continue
                if allowed_mask is not None and not allowed_mask[doc_idx]:
                    continue
                results.append((int(doc_idx), float(sc)))
                if len(results) >= valid_k:
                    break
            return results

        # Fallback exact Cosine Similarity bằng NumPy (toán học tương đương 100% IndexFlatIP)
        assert self.kb_embeddings is not None
        scores = self.kb_embeddings @ q_vec
        if allowed_mask is not None:
            scores = np.where(allowed_mask, scores, -np.inf)

        if valid_k < self.num_docs:
            part_idx = np.argpartition(scores, -valid_k)[-valid_k:]
            top_idx = part_idx[np.argsort(scores[part_idx])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]

        return [
            (int(idx), float(scores[idx]))
            for idx in top_idx
            if np.isfinite(scores[idx])
        ]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 10,
        rrf_k: int = 60,
        mode: SearchMode = "hybrid",
        linh_vuc: Optional[str] = None,
        so_hieu: Optional[str] = None,
        query_embedding: Optional[np.ndarray] = None,
        expand_siblings: bool = False,
        max_total_docs: int = 8,
    ) -> list[dict]:
        """
        Truy xuất Top-K đoạn luật liên quan nhất.
        - `mode="hybrid"`: Lấy Top-`candidate_k` từ FAISS + Top-`candidate_k` từ BM25 rồi gộp hạng RRF (`k=60`).
        - `mode="dense"`: Chỉ dùng FAISS / Dense Cosine Similarity.
        - `mode="bm25"`: Chỉ dùng BM25Okapi.
        """
        if not query or not query.strip():
            return []

        allowed_mask = self._build_allowed_mask(linh_vuc=linh_vuc, so_hieu=so_hieu)
        fetch_k = max(top_k, candidate_k)

        dense_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[int, float]] = []

        if mode in ("hybrid", "dense"):
            dense_hits = self._search_dense(
                query,
                k=fetch_k if mode == "hybrid" else top_k,
                allowed_mask=allowed_mask,
                query_embedding=query_embedding,
            )
        if mode in ("hybrid", "bm25"):
            bm25_hits = self._search_bm25(
                query,
                k=fetch_k if mode == "hybrid" else top_k,
                allowed_mask=allowed_mask,
            )

        dense_rank_map: dict[int, int] = {idx: r for r, (idx, _) in enumerate(dense_hits, start=1)}
        dense_score_map: dict[int, float] = {idx: sc for idx, sc in dense_hits}
        bm25_rank_map: dict[int, int] = {idx: r for r, (idx, _) in enumerate(bm25_hits, start=1)}
        bm25_score_map: dict[int, float] = {idx: sc for idx, sc in bm25_hits}

        if mode == "dense":
            ranked_indices = [idx for idx, _ in dense_hits[:top_k]]
            rrf_map = {idx: dense_score_map[idx] for idx in ranked_indices}
        elif mode == "bm25":
            ranked_indices = [idx for idx, _ in bm25_hits[:top_k]]
            rrf_map = {idx: bm25_score_map[idx] for idx in ranked_indices}
        else:
            # Công thức RRF chuẩn (Cormack et al., 2009): 1/(k + rank_FAISS) + 1/(k + rank_BM25)
            candidate_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
            rrf_map = {}
            for idx in candidate_ids:
                score = 0.0
                if idx in dense_rank_map:
                    score += 1.0 / (rrf_k + dense_rank_map[idx])
                if idx in bm25_rank_map:
                    score += 1.0 / (rrf_k + bm25_rank_map[idx])
                rrf_map[idx] = score

            ranked_indices = sorted(
                candidate_ids,
                key=lambda i: (
                    rrf_map[i],
                    dense_score_map.get(i, -1e9),
                    bm25_score_map.get(i, -1e9),
                ),
                reverse=True,
            )[:top_k]

        output: list[dict] = []
        for rank_pos, idx in enumerate(ranked_indices, start=1):
            doc = self.docstore[idx]
            item = {k: v for k, v in doc.items() if k != "index_text"}
            item.update(
                {
                    "rank": rank_pos,
                    "rrf_score": round(float(rrf_map.get(idx, 0.0)), 6),
                    "dense_score": round(float(dense_score_map[idx]), 6) if idx in dense_score_map else None,
                    "bm25_score": round(float(bm25_score_map[idx]), 6) if idx in bm25_score_map else None,
                    "dense_rank": dense_rank_map.get(idx),
                    "bm25_rank": bm25_rank_map.get(idx),
                }
            )
            output.append(item)

        # Sibling-Clause Expansion (Dataset v3.0 — Option 4): khi câu hỏi khái quát chế tài,
        # tự động gom thêm các Khoản cùng Điều với Top-1 để mô hình tổng hợp đủ mọi khung chế tài.
        if expand_siblings and output and is_broad_sanction_query(query):
            top1 = output[0]
            art_key = (str(top1.get("so_hieu") or "").strip(), str(top1.get("dieu_so") or "").strip())
            sibling_indices = self.article_to_indices.get(art_key, [])
            existing_cids = {str(x["chunk_id"]) for x in output}
            for s_idx in sibling_indices:
                if len(output) >= max(top_k, max_total_docs):
                    break
                s_doc = self.docstore[s_idx]
                s_cid = str(s_doc["chunk_id"])
                if s_cid in existing_cids:
                    continue
                if allowed_mask is not None and not allowed_mask[s_idx]:
                    continue
                item = {k: v for k, v in s_doc.items() if k != "index_text"}
                item.update(
                    {
                        "rank": len(output) + 1,
                        "rrf_score": round(float(top1.get("rrf_score") or 0.0) * 0.95, 6),
                        "dense_score": None,
                        "bm25_score": None,
                        "dense_rank": None,
                        "bm25_rank": None,
                        "is_sibling_expansion": True,
                    }
                )
                output.append(item)
                existing_cids.add(s_cid)

        return output

    def evaluate_dataset(
        self,
        test_rows: list[dict],
        *,
        query_embeddings: Optional[np.ndarray] = None,
        query_ids: Optional[list[str]] = None,
        question_field: str = "question",
        modes: tuple[SearchMode, ...] = ("bm25", "dense", "hybrid"),
        candidate_k: int = 10,
        rrf_k: int = 60,
        eval_top_k: int = 10,
    ) -> dict:
        """
        Đánh giá tách bạch tầng Retrieval trên tập test v2.1 (hỗ trợ cả single-hop & multi-hop):
        - Chunk-level:
          * `any_hit_at_{1,3,5,10}` (đồng thời giữ alias `recall_at_{1,3,5,10}` để tương thích ngược).
          * `full_evidence_at_{1,3,5,10}`: truy xuất đủ 100% `evidence_chunk_ids`.
          * `evidence_recall_at_{1,3,5,10}`: tỷ lệ trung bình bằng chứng truy xuất trúng.
          * `mrr_at_5`: Reciprocal Rank theo chunk vàng xuất hiện sớm nhất trong Top-5.
        - Article-level `(so_hieu, dieu_so)`: `recall_at_1`, `recall_at_5`, `full_evidence_at_5`, `mrr_at_5`.
        - Hỗ trợ `question_field="question_raw"` để đo độ bền chịu lỗi chính tả/nhầm dấu (ViLexNorm).
        """
        if not test_rows:
            raise ValueError("Tap test rong, khong the danh gia.")

        queries: list[str] = [
            str(r.get(question_field) or "").strip() or str(r.get("question") or "").strip()
            for r in test_rows
        ]

        if query_ids is not None:
            row_qids = [str(r.get("qa_id") or "") for r in test_rows]
            if len(query_ids) != len(row_qids) or any(a != b for a, b in zip(query_ids, row_qids)):
                raise ValueError(
                    f"Thu tu/so luong qa_id trong file embeddings ({len(query_ids)}) "
                    f"khong khop tap test ({len(row_qids)}). Hay encode lai embeddings cho ban v2.1!"
                )

        needs_dense = any(m in ("dense", "hybrid") for m in modes)
        q_embs = query_embeddings
        if needs_dense and q_embs is None:
            q_embs = self.encode_queries(queries)
        if q_embs is not None and len(q_embs) != len(test_rows):
            raise ValueError(
                f"So luong query_embeddings ({len(q_embs)}) khong khop so mau test ({len(test_rows)}). "
                "Neu dang dung file .npy cua v1.0 cho test v2.1, hay chay lai encode_bge_m3_colab.ipynb!"
            )

        report_modes: dict[str, dict] = {}
        for mode in modes:
            if mode in ("dense", "hybrid") and not self.has_dense:
                continue
            if mode in ("bm25", "hybrid") and not self.has_bm25:
                continue

            t0 = time.perf_counter()
            n = len(test_rows)
            any_hits = {1: 0, 3: 0, 5: 0, 10: 0}
            full_hits = {1: 0, 3: 0, 5: 0, 10: 0}
            ev_recalls = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0}
            chunk_mrr5 = 0.0

            art_any_hits = {1: 0, 5: 0}
            art_full_hits5 = 0
            art_mrr5 = 0.0

            by_domain: dict[str, list[int]] = defaultdict(list)
            by_qtype: dict[str, list[int]] = defaultdict(list)
            by_style: dict[str, list[int]] = defaultdict(list)
            by_hop: dict[str, list[int]] = defaultdict(list)
            missed_samples: list[dict] = []

            for i, row in enumerate(test_rows):
                raw_ev = row.get("evidence_chunk_ids")
                if isinstance(raw_ev, list) and raw_ev:
                    gold_cids = [str(x).strip() for x in raw_ev if str(x).strip()]
                else:
                    gold_cids = [str(row["chunk_id"]).strip()]
                gold_cid_set = set(gold_cids)

                gold_art_set: set[tuple[str, str]] = set()
                for cid in gold_cids:
                    doc_idx = self.chunk_id_to_idx.get(cid)
                    if doc_idx is not None:
                        doc = self.docstore[doc_idx]
                        gold_art_set.add((str(doc.get("so_hieu") or ""), str(doc.get("dieu_so") or "")))
                if not gold_art_set:
                    gold_art_set.add((str(row.get("so_hieu") or ""), str(row.get("dieu_so") or "")))

                q_vec = q_embs[i] if q_embs is not None else None
                hits = self.search(
                    queries[i],
                    top_k=max(eval_top_k, 10),
                    candidate_k=max(candidate_k, 10),
                    rrf_k=rrf_k,
                    mode=mode,
                    query_embedding=q_vec,
                )
                pred_cids = [h["chunk_id"] for h in hits]
                pred_arts = [(str(h.get("so_hieu") or ""), str(h.get("dieu_so") or "")) for h in hits]

                # Chunk-level multi-evidence metrics
                for k_val in (1, 3, 5, 10):
                    top_k_set = set(pred_cids[:k_val])
                    inter_cnt = len(gold_cid_set & top_k_set)
                    if inter_cnt > 0:
                        any_hits[k_val] += 1
                    if inter_cnt == len(gold_cid_set):
                        full_hits[k_val] += 1
                    ev_recalls[k_val] += inter_cnt / max(1, len(gold_cid_set))

                c_ranks = [idx + 1 for idx, cid in enumerate(pred_cids[:5]) if cid in gold_cid_set]
                if c_ranks:
                    chunk_mrr5 += 1.0 / min(c_ranks)

                any5_flag = 1 if (gold_cid_set & set(pred_cids[:5])) else 0
                full5_flag = 1 if gold_cid_set.issubset(set(pred_cids[:5])) else 0

                by_domain[str(row.get("linh_vuc") or "unknown")].append(any5_flag)
                by_qtype[str(row.get("question_type") or "unknown")].append(any5_flag)
                by_style[str(row.get("query_style") or "unknown")].append(any5_flag)
                by_hop[str(row.get("hop_type") or ("multi_hop" if len(gold_cid_set) >= 2 else "single_hop"))].append(
                    full5_flag
                )

                # Article-level metrics
                top1_arts = set(pred_arts[:1])
                top5_arts = set(pred_arts[:5])
                if gold_art_set & top1_arts:
                    art_any_hits[1] += 1
                if gold_art_set & top5_arts:
                    art_any_hits[5] += 1
                if gold_art_set.issubset(top5_arts):
                    art_full_hits5 += 1

                a_ranks = [idx + 1 for idx, a in enumerate(pred_arts[:5]) if a in gold_art_set]
                if a_ranks:
                    art_mrr5 += 1.0 / min(a_ranks)

                if not full5_flag and len(missed_samples) < 15:
                    missed_samples.append(
                        {
                            "qa_id": row.get("qa_id"),
                            "question": queries[i],
                            "hop_type": row.get("hop_type", "single_hop"),
                            "gold_chunk_ids": gold_cids,
                            "matched_in_top5": sorted(gold_cid_set & set(pred_cids[:5])),
                            "top3_pred": [
                                f"{h['chunk_id']} (rrf={h['rrf_score']})" for h in hits[:3]
                            ],
                        }
                    )

            elapsed = time.perf_counter() - t0
            r5_chunk = any_hits[5] / n
            report_modes[mode] = {
                "num_queries": n,
                "elapsed_seconds": round(elapsed, 2),
                "avg_latency_ms": round(elapsed * 1000.0 / n, 2),
                "chunk_level": {
                    "recall_at_1": round(any_hits[1] / n, 4),
                    "recall_at_3": round(any_hits[3] / n, 4),
                    "recall_at_5": round(r5_chunk, 4),
                    "recall_at_10": round(any_hits[10] / n, 4),
                    "any_hit_at_1": round(any_hits[1] / n, 4),
                    "any_hit_at_3": round(any_hits[3] / n, 4),
                    "any_hit_at_5": round(r5_chunk, 4),
                    "any_hit_at_10": round(any_hits[10] / n, 4),
                    "full_evidence_at_1": round(full_hits[1] / n, 4),
                    "full_evidence_at_3": round(full_hits[3] / n, 4),
                    "full_evidence_at_5": round(full_hits[5] / n, 4),
                    "full_evidence_at_10": round(full_hits[10] / n, 4),
                    "evidence_recall_at_1": round(ev_recalls[1] / n, 4),
                    "evidence_recall_at_3": round(ev_recalls[3] / n, 4),
                    "evidence_recall_at_5": round(ev_recalls[5] / n, 4),
                    "evidence_recall_at_10": round(ev_recalls[10] / n, 4),
                    "mrr_at_5": round(chunk_mrr5 / n, 4),
                },
                "article_level": {
                    "recall_at_1": round(art_any_hits[1] / n, 4),
                    "recall_at_5": round(art_any_hits[5] / n, 4),
                    "full_evidence_at_5": round(art_full_hits5 / n, 4),
                    "mrr_at_5": round(art_mrr5 / n, 4),
                },
                "pass_recall5_gate_85pct": bool(r5_chunk >= RECALL_GATE_THRESHOLD),
                "chunk_recall5_by_domain": {
                    k: round(sum(v) / len(v), 4) for k, v in sorted(by_domain.items())
                },
                "chunk_recall5_by_question_type": {
                    k: round(sum(v) / len(v), 4) for k, v in sorted(by_qtype.items())
                },
                "chunk_recall5_by_query_style": {
                    k: round(sum(v) / len(v), 4) for k, v in sorted(by_style.items())
                },
                "full_evidence5_by_hop_type": {
                    k: round(sum(v) / len(v), 4) for k, v in sorted(by_hop.items())
                },
                "sample_misses": missed_samples,
            }

        return {
            "index_dir": str(self.index_dir),
            "num_docs": self.num_docs,
            "question_field": question_field,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "recall_gate_threshold": RECALL_GATE_THRESHOLD,
            "modes": report_modes,
        }


def _find_companion_qa_ids(emb_path: Path) -> Optional[list[str]]:
    """Tự động tìm file `*_qa_ids.json` đi kèm với file `*_query_embeddings.npy` để kiểm tra khớp thứ tự."""
    name = emb_path.name
    candidates: list[Path] = []
    if name.endswith("_query_embeddings.npy"):
        prefix = name[: -len("_query_embeddings.npy")]
        candidates.append(emb_path.with_name(f"{prefix}_qa_ids.json"))
    candidates.append(emb_path.with_suffix(".qa_ids.json"))
    for c in candidates:
        if c.exists():
            data = json.loads(c.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data]
    return None


def _print_mode_summary(title: str, report: dict) -> None:
    print(f"\n=== {title} ===")
    for m, metrics in report["modes"].items():
        cl = metrics["chunk_level"]
        al = metrics["article_level"]
        gate = "PASS (>=85%)" if metrics["pass_recall5_gate_85pct"] else "INFO (<85%)"
        print(
            f"  - {m:<6} | Any@5={cl['any_hit_at_5']*100:5.2f}% | "
            f"FullEv@5={cl['full_evidence_at_5']*100:5.2f}% | "
            f"EvR@5={cl['evidence_recall_at_5']*100:5.2f}% | "
            f"MRR@5={cl['mrr_at_5']:.4f} | Art@5={al['recall_at_5']*100:5.2f}% | {gate}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6: Hybrid Retriever (FAISS + BM25 + RRF)")
    p.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Thu muc chua chi muc (mac dinh: data/index)")
    p.add_argument("--dataset-dir", type=Path, default=BASE_DIR / "data" / "dataset", help="Thu muc chua bo dataset v2.1")
    p.add_argument("--query", default=None, help="Cau hoi don le de truy van thu nghiem")
    p.add_argument("--mode", choices=("hybrid", "dense", "bm25"), default="hybrid", help="Che do truy van don le")
    p.add_argument("--top-k", type=int, default=5, help="So ket qua tra ve (mac dinh: 5)")
    p.add_argument("--candidate-k", type=int, default=10, help="Top-N ung vien lay tu moi nhanh cho RRF (mac dinh: 10)")
    p.add_argument("--rrf-k", type=int, default=60, help="Hang so RRF k (mac dinh: 60)")
    p.add_argument("--linh-vuc", default=None, help="Loc theo linh vuc (giao_thong, hinh_su_dan_su, kinh_te, y_te)")
    p.add_argument("--so-hieu", default=None, help="Loc theo so hieu van ban (vd: 168/2024/NĐ-CP)")
    p.add_argument("--eval-test", type=Path, default=None, help="Chay danh gia Recall@5/MRR@5 tren 1 file JSONL")
    p.add_argument("--question-field", default="question", help="Truong cau hoi khi danh gia (mac dinh: question; hoac question_raw)")
    p.add_argument("--query-embeddings", type=Path, default=None, help="File .npy embeddings cua tap test (tu Colab Pro)")
    p.add_argument(
        "--eval-v2-suite",
        action="store_true",
        help="Chay danh gia tron bo 4 lat cat Dataset v2.1 (test, test_real_queries clean & raw, test_multihop)",
    )
    p.add_argument(
        "--allow-cpu-encode",
        action="store_true",
        help="Cho phep tu encode BAAI/bge-m3 tren CPU neu thieu file .npy (khuyen nghi chi dung khi thieu file nho)",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=("bm25", "dense", "hybrid"),
        default=["bm25", "dense", "hybrid"],
        help="Cac che do chay khi dung --eval-test hoac --eval-v2-suite",
    )
    p.add_argument(
        "--save-report",
        type=Path,
        default=None,
        help="Duong dan luu bao cao JSON (mac dinh: retrieval_eval_report_v2.json voi --eval-v2-suite)",
    )
    p.add_argument("--device", default=None, help="Thiet bi encode query (cpu | cuda)")
    p.add_argument("--verbose", action="store_true", help="Bat debug log")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)

    index_dir = args.index_dir if args.index_dir.is_absolute() else (BASE_DIR / args.index_dir)
    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (BASE_DIR / args.dataset_dir)
    retriever = HybridRetriever(index_dir=index_dir, device=args.device, load_encoder=False)

    if args.query:
        mode = args.mode
        if mode in ("hybrid", "dense") and not retriever.has_dense:
            logger.warning("Chua co chi muc Dense -> tu dong chuyen sang che do `bm25` de thu nghiem.")
            mode = "bm25"

        hits = retriever.search(
            args.query,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
            mode=mode,
            linh_vuc=args.linh_vuc,
            so_hieu=args.so_hieu,
        )
        print(f"\n=== KET QUA TRUY VAN (mode={mode}, top_k={args.top_k}) ===")
        print(f"Cau hoi: {args.query}\n")
        for h in hits:
            print(
                f"[{h['rank']}] {h['chunk_id']} | rrf={h['rrf_score']} "
                f"(dense={h['dense_score']} #{h['dense_rank']}, bm25={h['bm25_score']} #{h['bm25_rank']})"
            )
            print(f"    {h['law_name']} — {h['article_number']}")
            print(f"    Tom tat: {h.get('action_summary', '')[:160]}")
        return 0

    if args.eval_v2_suite:
        suite_specs = (
            ("test", "test.jsonl", "question", "test_query_embeddings.npy"),
            ("test_real_queries_clean", "test_real_queries.jsonl", "question", "test_real_query_embeddings.npy"),
            ("test_real_queries_raw", "test_real_queries.jsonl", "question_raw", "test_real_raw_query_embeddings.npy"),
            ("test_multihop", "test_multihop.jsonl", "question", "test_multihop_query_embeddings.npy"),
        )
        needs_dense = any(m in ("dense", "hybrid") for m in args.modes)
        suites_out: dict[str, dict] = {}

        for suite_key, fname, q_field, emb_name in suite_specs:
            rows = load_jsonl(dataset_dir / fname)
            emb_path = index_dir / emb_name
            q_embs = None
            q_ids = None
            if needs_dense:
                if emb_path.exists():
                    q_embs = np.load(emb_path)
                    q_ids = _find_companion_qa_ids(emb_path)
                elif not args.allow_cpu_encode:
                    raise FileNotFoundError(
                        f"Khong tim thay `{emb_path}` cho lat cat `{suite_key}`. "
                        "Hay chay `notebooks/encode_bge_m3_colab.ipynb` tren Colab Pro roi giai nen vao `data/index/` "
                        "(hoac truyen `--modes bm25` de test nhanh tren CPU)."
                    )

            rep = retriever.evaluate_dataset(
                rows,
                query_embeddings=q_embs,
                query_ids=q_ids,
                question_field=q_field,
                modes=tuple(args.modes),  # type: ignore[arg-type]
                candidate_k=args.candidate_k,
                rrf_k=args.rrf_k,
            )
            suites_out[suite_key] = rep
            _print_mode_summary(f"STAGE 6 v2.1 — {suite_key} ({len(rows)} mau, field={q_field})", rep)

        unified_report = {
            "dataset_version": "v2.1",
            "index_dir": str(index_dir),
            "num_docs": retriever.num_docs,
            "candidate_k": args.candidate_k,
            "rrf_k": args.rrf_k,
            "modes_evaluated": list(args.modes),
            "suites": suites_out,
        }
        save_path = (
            args.save_report
            if args.save_report is not None
            else (index_dir / "retrieval_eval_report_v2.json")
        )
        if not save_path.is_absolute():
            save_path = BASE_DIR / save_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(unified_report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Da luu bao cao Stage 6 v2.1 hop nhat tai: %s", save_path)
        return 0

    if args.eval_test:
        test_path = args.eval_test if args.eval_test.is_absolute() else (BASE_DIR / args.eval_test)
        test_rows = load_jsonl(test_path)
        q_embs = None
        q_ids = None
        if args.query_embeddings is not None:
            q_path = (
                args.query_embeddings
                if args.query_embeddings.is_absolute()
                else (BASE_DIR / args.query_embeddings)
            )
            q_embs = np.load(q_path)
            q_ids = _find_companion_qa_ids(q_path)

        report = retriever.evaluate_dataset(
            test_rows,
            query_embeddings=q_embs,
            query_ids=q_ids,
            question_field=args.question_field,
            modes=tuple(args.modes),  # type: ignore[arg-type]
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
        )
        save_path = (
            args.save_report
            if args.save_report is not None
            else (index_dir / "retrieval_eval_report.json")
        )
        if not save_path.is_absolute():
            save_path = BASE_DIR / save_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        _print_mode_summary(f"KET QUA DANH GIA RETRIEVAL ({len(test_rows)} mau test)", report)
        logger.info("Da luu bao cao chi tiet tai: %s", save_path)
        return 0

    logger.info("Hay truyen `--query`, `--eval-test`, hoac `--eval-v2-suite`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
