"""
Chặng 3 (Bước 2): Ghép nối & căn chỉnh 1-1 `v3_delta_embeddings.npy` (từ Colab `BAAI/bge-m3`)
với `train_query_embeddings.npy` của Baseline Gốc v2.1 để tạo bộ `.npy` + `*_qa_ids.json`
sẵn sàng cho `pack_raft.py --preset v3` và `prepare_eval_inputs.py --suite v3`.

Ví dụ sử dụng:
  # 1. Tự kiểm thử logic ghép nối & L2-norm trên dữ liệu giả lập (0 cần Colab):
  python src/retrieval/merge_v3_embeddings.py --self-test

  # 2. Chạy chính thức sau khi giải nén `v3_delta_embeddings.npy` vào `data/index/`:
  python src/retrieval/merge_v3_embeddings.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Optional

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, INDEX_DIR
from src.common.io_utils import load_jsonl, setup_logging, write_jsonl

DEFAULT_V3_DIR = DATASET_DIR / "v3"


def _l2_verify(mat: np.ndarray, name: str) -> None:
    if mat.size == 0:
        return
    norms = np.linalg.norm(mat, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{name}: vector chua chuan hoa L2 (min={norms.min():.4f}, max={norms.max():.4f})")


def build_aligned_v3_embeddings(
    *,
    v3_dir: Path = DEFAULT_V3_DIR,
    index_dir: Path = INDEX_DIR,
    delta_emb_path: Optional[Path] = None,
    delta_ids_path: Optional[Path] = None,
    logger=None,
) -> dict[str, tuple[int, int]]:
    delta_emb_p = delta_emb_path or (index_dir / "v3_delta_embeddings.npy")
    delta_ids_p = delta_ids_path or (index_dir / "v3_delta_qa_ids.json")
    v21_train_emb_p = index_dir / "train_query_embeddings.npy"
    v21_train_ids_p = index_dir / "train_qa_ids.json"

    for p in (delta_emb_p, delta_ids_p, v21_train_emb_p, v21_train_ids_p):
        if not p.exists():
            raise FileNotFoundError(f"Thieu file embedding dau vao: {p}")

    v21_mat = np.asarray(np.load(v21_train_emb_p), dtype=np.float32)
    v21_ids = json.loads(v21_train_ids_p.read_text(encoding="utf-8"))
    delta_mat = np.asarray(np.load(delta_emb_p), dtype=np.float32)
    delta_ids = json.loads(delta_ids_p.read_text(encoding="utf-8"))

    assert len(v21_ids) == v21_mat.shape[0], "Lech train_qa_ids vs train_query_embeddings"
    assert len(delta_ids) == delta_mat.shape[0], "Lech v3_delta_qa_ids vs v3_delta_embeddings"

    vec_by_id: dict[str, np.ndarray] = {}
    for qid, vec in zip(v21_ids, v21_mat):
        vec_by_id[str(qid)] = vec
    for qid, vec in zip(delta_ids, delta_mat):
        vec_by_id[str(qid)] = vec

    specs = [
        ("train_v3", v3_dir / "train_v3.jsonl", "train_v3_query_embeddings.npy", "train_v3_qa_ids.json"),
        ("test_broad_sanction", v3_dir / "test_broad_sanction.jsonl", "test_broad_sanction_query_embeddings.npy", "test_broad_sanction_qa_ids.json"),
        ("test_real_public_v3", v3_dir / "test_real_public_v3.jsonl", "test_real_public_v3_query_embeddings.npy", "test_real_public_v3_qa_ids.json"),
        ("test_persona_scenario", v3_dir / "test_persona_scenario.jsonl", "test_persona_scenario_query_embeddings.npy", "test_persona_scenario_qa_ids.json"),
        ("test_ood_external", v3_dir / "test_ood_external.jsonl", "test_ood_external_query_embeddings.npy", "test_ood_external_qa_ids.json"),
        ("test_abstention_v3", v3_dir / "test_abstention_v3.jsonl", "test_abstention_v3_query_embeddings.npy", "test_abstention_v3_qa_ids.json"),
    ]

    summary: dict[str, tuple[int, int]] = {}
    for label, ds_path, out_emb_name, out_ids_name in specs:
        if not ds_path.exists():
            continue
        rows = load_jsonl(ds_path)
        if not rows:
            continue
        qids = [str(r["qa_id"]) for r in rows]
        missing = [qid for qid in qids if qid not in vec_by_id]
        if missing:
            raise KeyError(f"[{label}] Thieu {len(missing)} qa_id trong embeddings (vd: {missing[:3]})")
        mat = np.ascontiguousarray(np.stack([vec_by_id[qid] for qid in qids], axis=0), dtype=np.float32)
        _l2_verify(mat, label)
        np.save(index_dir / out_emb_name, mat)
        (index_dir / out_ids_name).write_text(json.dumps(qids, ensure_ascii=False), encoding="utf-8")
        summary[label] = (int(mat.shape[0]), int(mat.shape[1]))
        if logger:
            logger.info("[%-22s] %s -> shape=%s", label, out_emb_name, mat.shape)

    return summary


def run_self_test(logger) -> None:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        v3_dir = root / "v3"
        idx_dir = root / "index"
        v3_dir.mkdir()
        idx_dir.mkdir()

        def _rand_unit(n: int, dim: int = 16) -> np.ndarray:
            m = rng.normal(size=(n, dim)).astype(np.float32)
            return m / np.linalg.norm(m, axis=1, keepdims=True)

        v21_ids = ["Q1", "Q2"]
        delta_ids = ["Q3", "TB1", "OOD1", "ABS1"]
        np.save(idx_dir / "train_query_embeddings.npy", _rand_unit(2))
        (idx_dir / "train_qa_ids.json").write_text(json.dumps(v21_ids), encoding="utf-8")
        np.save(idx_dir / "v3_delta_embeddings.npy", _rand_unit(4))
        (idx_dir / "v3_delta_qa_ids.json").write_text(json.dumps(delta_ids), encoding="utf-8")

        write_jsonl([{"qa_id": "Q1"}, {"qa_id": "Q2"}, {"qa_id": "Q3"}], v3_dir / "train_v3.jsonl")
        write_jsonl([{"qa_id": "TB1"}], v3_dir / "test_broad_sanction.jsonl")
        write_jsonl([{"qa_id": "OOD1"}], v3_dir / "test_ood_external.jsonl")
        write_jsonl([{"qa_id": "ABS1"}], v3_dir / "test_abstention_v3.jsonl")

        summary = build_aligned_v3_embeddings(v3_dir=v3_dir, index_dir=idx_dir, logger=logger)
        assert summary["train_v3"] == (3, 16)
        assert summary["test_broad_sanction"] == (1, 16)
        logger.info("[SELF-TEST PASS] %s", summary)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chặng 3: Ghép nối & căn chỉnh embedding v3.0")
    parser.add_argument("--v3-dir", type=Path, default=DEFAULT_V3_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    logger = setup_logging("merge_v3_embeddings")
    if args.self_test:
        run_self_test(logger)
        return 0
    build_aligned_v3_embeddings(v3_dir=args.v3_dir, index_dir=args.index_dir, logger=logger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
