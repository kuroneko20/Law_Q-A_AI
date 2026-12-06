"""
Giai đoạn 5: Xây dựng chỉ mục Truy xuất Lai (FAISS Dense + BM25 Lexical + Docstore).

Đầu vào : `data/structured/legal_kb.jsonl` (5.501 bản ghi có cấu trúc)
Đầu ra  : `data/index/`
  - `docstore.jsonl`    : Kho bản ghi đã chuẩn hóa `law_name` có dấu kèm `doc_idx` và `index_text`
  - `bm25.pkl`          : Chỉ mục BM25Okapi sử dụng tokenizer pháp lý tiếng Việt
  - `faiss.index`       : Vector index `IndexFlatIP` (Cosine Similarity trên vector L2-normalized)
  - `kb_embeddings.npy` : Ma trận vector `float32` L2-normalized (tùy chọn / dự phòng đồng bộ)
  - `index_meta.json`   : Metadata & SHA-256 checksum kiểm tra toàn vẹn thứ tự `chunk_id`

Ví dụ sử dụng:
  # 1. Chỉ dựng Docstore + BM25 trên máy cá nhân (CPU, mất ~2 giây):
  python src/retrieval/build_index.py --bm25-only

  # 2. Dựng đủ FAISS + BM25 từ embeddings đã encode trên Colab Pro (mất ~2 giây):
  python src/retrieval/build_index.py --from-embeddings data/index/kb_embeddings.npy

  # 3. Tự encode BAAI/bge-m3 trực tiếp (khuyến nghị dùng GPU hoặc truyền --limit để smoke test):
  python src/retrieval/build_index.py --batch-size 16 --save-embeddings
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import pickle
import time
from typing import Optional

import numpy as np

try:
    from src.retrieval.text_utils import (
        INDEX_TEXT_VERSION,
        build_index_text,
        canonical_law_name,
        compute_chunk_ids_sha256,
        load_jsonl,
        write_jsonl,
        tokenize_vietnamese_legal,
    )
except ImportError:
    from text_utils import (  # type: ignore[no-redef]
        INDEX_TEXT_VERSION,
        build_index_text,
        canonical_law_name,
        compute_chunk_ids_sha256,
        load_jsonl,
        write_jsonl,
        tokenize_vietnamese_legal,
    )

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = BASE_DIR / "data" / "structured" / "legal_kb.jsonl"
DEFAULT_OUT_DIR = BASE_DIR / "data" / "index"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"


def setup_logging(verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("build_index")


def prepare_docstore_records(kb_rows: list[dict]) -> list[dict]:
    """
    Chuyển bản ghi từ `legal_kb.jsonl` sang bản ghi `docstore.jsonl`:
    - Giữ nguyên toàn bộ metadata gốc để phục vụ RAFT, Eval và Gradio App.
    - Chuẩn hóa `law_name` sang tiếng Việt có dấu theo `so_hieu`.
    - Gắn `doc_idx` (0..N-1) và chuỗi `index_text` chuẩn thiết kế.
    """
    docstore: list[dict] = []
    seen_ids: set[str] = set()

    for idx, row in enumerate(kb_rows):
        cid = str(row.get("chunk_id") or "").strip()
        if not cid:
            raise ValueError(f"Ban ghi tai dong {idx + 1} thieu `chunk_id`.")
        if cid in seen_ids:
            raise ValueError(f"Phat hien trung lap `chunk_id`: {cid}")
        seen_ids.add(cid)

        rec = dict(row)
        rec["doc_idx"] = idx
        rec["law_name"] = canonical_law_name(
            str(row.get("so_hieu") or ""),
            str(row.get("law_name") or ""),
        )
        rec["index_text"] = build_index_text(rec)
        docstore.append(rec)

    return docstore


def build_bm25_index(docstore: list[dict], out_path: Path, logger: logging.Logger) -> None:
    """Xây dựng chỉ mục lexical `BM25Okapi` và lưu dạng pickle kèm phiên bản tokenizer."""
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise RuntimeError(
            "Chua cai dat thu vien `rank_bm25`. Hay chay: pip install rank-bm25"
        ) from exc

    t0 = time.perf_counter()
    tokenized_corpus = [tokenize_vietnamese_legal(rec["index_text"]) for rec in docstore]
    bm25 = BM25Okapi(tokenized_corpus)

    payload = {
        "bm25": bm25,
        "num_docs": len(docstore),
        "index_text_version": INDEX_TEXT_VERSION,
        "chunk_ids_sha256": compute_chunk_ids_sha256(r["chunk_id"] for r in docstore),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    avg_tokens = sum(len(t) for t in tokenized_corpus) / max(1, len(tokenized_corpus))
    logger.info(
        "[BM25] Hoan tat trong %.2fs | docs=%d | avg_tokens=%.1f | output=%s (%.2f MB)",
        time.perf_counter() - t0,
        len(docstore),
        avg_tokens,
        out_path,
        out_path.stat().st_size / 1048576,
    )


def l2_normalize_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Chuẩn hóa L2 theo từng hàng để Inner Product tương đương chính xác Cosine Similarity."""
    mat = np.asarray(embeddings, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Ma tran embeddings phai co 2 chieu (N, D), nhan duoc shape={mat.shape}")
    if not np.isfinite(mat).all():
        raise ValueError("Ma tran embeddings chua gia tri NaN hoac Inf.")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(mat / norms, dtype=np.float32)


def encode_texts_bge_m3(
    texts: list[str],
    *,
    model_name: str,
    batch_size: int,
    max_length: int,
    device: Optional[str],
    logger: logging.Logger,
) -> np.ndarray:
    """Encode danh sách văn bản bằng `BAAI/bge-m3` qua `sentence-transformers`."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Chua cai dat `sentence-transformers`. Hay chay: pip install sentence-transformers "
            "hoac dung `--from-embeddings` sau khi encode tren Colab Pro."
        ) from exc

    logger.info(
        "[Dense] Dang tai model %s (device=%s, max_length=%d, batch_size=%d)...",
        model_name,
        device or "auto",
        max_length,
        batch_size,
    )
    t0 = time.perf_counter()
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_length

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    mat = l2_normalize_matrix(embeddings)
    logger.info(
        "[Dense] Da encode %d van ban -> shape=%s trong %.1fs",
        len(texts),
        mat.shape,
        time.perf_counter() - t0,
    )
    return mat


def load_and_verify_embeddings(
    emb_path: Path,
    expected_chunk_ids: list[str],
    chunk_ids_path: Optional[Path],
    logger: logging.Logger,
) -> np.ndarray:
    """Nạp embeddings từ file `.npy` và xác thực tuyệt đối số lượng + thứ tự `chunk_id`."""
    if not emb_path.exists():
        raise FileNotFoundError(f"Khong tim thay file embeddings: {emb_path}")

    mat = l2_normalize_matrix(np.load(emb_path))
    if mat.shape[0] != len(expected_chunk_ids):
        raise ValueError(
            f"Lech so luong vector trong {emb_path}: co {mat.shape[0]} dong, "
            f"nhung docstore co {len(expected_chunk_ids)} ban ghi."
        )

    # Tự động dò file chunk_ids.json đi kèm nếu người dùng không truyền tường minh
    candidate_id_files = []
    if chunk_ids_path is not None:
        candidate_id_files.append(chunk_ids_path)
    else:
        candidate_id_files.extend(
            [
                emb_path.with_name(f"{emb_path.stem}_chunk_ids.json"),
                emb_path.parent / "kb_chunk_ids.json",
                emb_path.parent / "chunk_ids.json",
            ]
        )

    verified_file = next((p for p in candidate_id_files if p.exists()), None)
    if verified_file is not None:
        saved_ids = json.loads(verified_file.read_text(encoding="utf-8"))
        if saved_ids != expected_chunk_ids:
            raise ValueError(
                f"Thu tu `chunk_id` trong {verified_file} KHONG KHOP voi `legal_kb.jsonl`. "
                "Hay kiem tra lai du lieu dau vao tren Colab Pro."
            )
        logger.info("[Verify] Khop 100%% thu tu %d chunk_id tu %s.", len(saved_ids), verified_file.name)
    else:
        logger.warning(
            "[Verify] Khong thay file chunk_ids.json di kem %s; da kiem tra khop so dong (%d).",
            emb_path.name,
            mat.shape[0],
        )

    return mat


def save_faiss_index(embeddings: np.ndarray, out_path: Path, logger: logging.Logger) -> bool:
    """
    Dựng `faiss.IndexFlatIP` (Cosine Similarity trên vector L2-normalized) và ghi ra đĩa.
    Trả về True nếu đã ghi `faiss.index`, False nếu môi trường chưa cài được `faiss-cpu`.
    """
    try:
        import faiss
    except ImportError:
        logger.warning(
            "[FAISS] Chua cai dat `faiss-cpu` tren moi truong nay -> bo qua ghi `faiss.index`. "
            "`HybridRetriever` van co the chay exact Cosine Similarity tu `kb_embeddings.npy`."
        )
        return False

    t0 = time.perf_counter()
    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))
    logger.info(
        "[FAISS] Da ghi IndexFlatIP(dim=%d, ntotal=%d) trong %.2fs -> %s (%.2f MB)",
        dim,
        index.ntotal,
        time.perf_counter() - t0,
        out_path,
        out_path.stat().st_size / 1048576,
    )
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Giai doan 5: Xay dung chi muc Hybrid Search (FAISS + BM25 + Docstore)"
    )
    p.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="File legal_kb.jsonl dau vao (mac dinh: data/structured/legal_kb.jsonl)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Thu muc xuat chi muc (mac dinh: data/index)",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"Ten model Dense Embedding (mac dinh: {DEFAULT_EMBEDDING_MODEL})",
    )
    p.add_argument(
        "--from-embeddings",
        type=Path,
        default=None,
        help="Nap truc tiep ma tran embeddings (.npy) da encode tu Colab Pro de dung faiss.index cuc nhanh",
    )
    p.add_argument(
        "--chunk-ids-file",
        type=Path,
        default=None,
        help="File JSON danh sach chunk_id di kem --from-embeddings de xac thuc thu tu",
    )
    p.add_argument(
        "--bm25-only",
        action="store_true",
        help="Chi xay docstore.jsonl va bm25.pkl (bo qua buoc encode Dense/FAISS)",
    )
    p.add_argument(
        "--save-embeddings",
        action="store_true",
        help="Luu kem ma tran kb_embeddings.npy (float32 L2-normalized) vao thu muc output",
    )
    p.add_argument("--batch-size", type=int, default=16, help="Batch size encode BAAI/bge-m3 (mac dinh: 16)")
    p.add_argument("--max-length", type=int, default=1024, help="Do dai token toi da khi encode (mac dinh: 1024)")
    p.add_argument("--device", default=None, help="Thiet bi encode: cpu | cuda (mac dinh tu dong)")
    p.add_argument("--limit", type=int, default=None, help="Gioi han so ban ghi de smoke test")
    p.add_argument("--verbose", action="store_true", help="Bat debug log")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(verbose=args.verbose)

    input_path = args.input if args.input.is_absolute() else (BASE_DIR / args.input)
    out_dir = args.output_dir if args.output_dir.is_absolute() else (BASE_DIR / args.output_dir)

    if not input_path.exists():
        logger.error("Khong tim thay file dau vao: %s", input_path)
        return 1

    kb_rows = load_jsonl(input_path)
    if args.limit is not None:
        kb_rows = kb_rows[: max(0, args.limit)]
    if not kb_rows:
        logger.error("File dau vao rong: %s", input_path)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    docstore = prepare_docstore_records(kb_rows)
    chunk_ids = [r["chunk_id"] for r in docstore]
    checksum = compute_chunk_ids_sha256(chunk_ids)

    docstore_path = out_dir / "docstore.jsonl"
    write_jsonl(docstore, docstore_path)
    logger.info(
        "[Docstore] Da ghi %d ban ghi (chuan hoa ten luat co dau) -> %s",
        len(docstore),
        docstore_path,
    )

    bm25_path = out_dir / "bm25.pkl"
    build_bm25_index(docstore, bm25_path, logger)

    has_faiss = False
    has_embeddings_npy = False
    embedding_dim: Optional[int] = None

    if not args.bm25_only:
        if args.from_embeddings is not None:
            emb_in = (
                args.from_embeddings
                if args.from_embeddings.is_absolute()
                else (BASE_DIR / args.from_embeddings)
            )
            cids_in = None
            if args.chunk_ids_file is not None:
                cids_in = (
                    args.chunk_ids_file
                    if args.chunk_ids_file.is_absolute()
                    else (BASE_DIR / args.chunk_ids_file)
                )
            embeddings = load_and_verify_embeddings(emb_in, chunk_ids, cids_in, logger)
        else:
            texts = [r["index_text"] for r in docstore]
            embeddings = encode_texts_bge_m3(
                texts,
                model_name=args.model,
                batch_size=max(1, args.batch_size),
                max_length=max(128, args.max_length),
                device=args.device,
                logger=logger,
            )

        embedding_dim = int(embeddings.shape[1])
        faiss_path = out_dir / "faiss.index"
        has_faiss = save_faiss_index(embeddings, faiss_path, logger)

        # Luôn lưu kb_embeddings.npy nếu người dùng yêu cầu HOẶC nếu chưa ghi được faiss.index
        npy_out = out_dir / "kb_embeddings.npy"
        if args.save_embeddings or not has_faiss or (args.from_embeddings is not None and npy_out.resolve() != emb_in.resolve()):
            np.save(npy_out, embeddings)
            has_embeddings_npy = True
            logger.info("[Dense] Da luu %s (%.2f MB)", npy_out, npy_out.stat().st_size / 1048576)
        elif npy_out.exists():
            has_embeddings_npy = True

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_kb": str(input_path.relative_to(BASE_DIR)).replace("\\", "/") if input_path.is_relative_to(BASE_DIR) else str(input_path),
        "num_docs": len(docstore),
        "index_text_version": INDEX_TEXT_VERSION,
        "chunk_ids_sha256": checksum,
        "embedding_model": args.model,
        "embedding_dim": embedding_dim,
        "has_bm25": True,
        "has_faiss": has_faiss,
        "has_embeddings_npy": has_embeddings_npy,
    }
    meta_path = out_dir / "index_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "=== HOAN TAT BUILD INDEX: docs=%d | bm25=%s | faiss=%s | embeddings_npy=%s | meta=%s ===",
        len(docstore),
        meta["has_bm25"],
        meta["has_faiss"],
        meta["has_embeddings_npy"],
        meta_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
