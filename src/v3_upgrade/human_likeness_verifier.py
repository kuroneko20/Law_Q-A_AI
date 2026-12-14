"""
Dataset v3.0 — v3 Stage 1: Hybrid Human-Likeness Verifier (Decision Tree + Critic Agent).

Kiến trúc kiểm định độ giống giọng người thật gồm 2 tầng:
  - Tầng 1 (Explainable Decision Tree — CPU, 0 đồng):
      Trích xuất 8 đặc trưng định lượng từ câu hỏi & văn bản luật, phân loại bằng
      `DecisionTreeClassifier(max_depth=4)` với 5-fold Stratified Cross-Validation.
      Xuất sơ đồ cây quyết định & Feature Importance + Confusion Matrix vào `docs/assets/`
      phục vụ trực tiếp cho Báo cáo Nghiên cứu.
  - Tầng 2 (LLM Critic Agent — chỉ chạy khi p_human < ngưỡng):
      Nhận xét lỗi "mùi AI / hành chính" cụ thể và đề xuất viết lại tự nhiên hơn (tối đa 2 vòng)
      sử dụng đúng bộ model Gemini tạo dữ liệu của dự án (`gemini-3.1-flash-lite` + fallback).

Ví dụ sử dụng:
  # Huấn luyện Decision Tree + 5-fold CV + xuất 2 biểu đồ báo cáo
  python src/v3_upgrade/human_likeness_verifier.py --train-tree

  # Kiểm toán phân bố điểm Human-Likeness trên tập train v2.1 hiện tại
  python src/v3_upgrade/human_likeness_verifier.py --audit-v2
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import random
import re
import sys
import time
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.common.constants import DATASET_DIR, ENV_FILE, KB_PATH
from src.common.io_utils import load_env_file, load_jsonl, setup_logging
from src.common.text_utils import tokenize_vietnamese_legal

DEFAULT_TRIAGE_REPORT = BASE_DIR / "data" / "human_review" / "human_queries_triage_report.json"
DEFAULT_CURATION_DIR = BASE_DIR / "data" / "curation"
DEFAULT_MODEL_PATH = DEFAULT_CURATION_DIR / "human_verifier_tree.pkl"
DEFAULT_REPORT_PATH = DEFAULT_CURATION_DIR / "human_verifier_report.json"
DEFAULT_ASSETS_DIR = BASE_DIR / "docs" / "assets"

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
)

FEATURE_NAMES: tuple[str, ...] = (
    "lexical_overlap_to_law",
    "word_count",
    "bureaucratic_density",
    "has_statute_ref",
    "colloquial_pronoun_count",
    "direct_consequence_intent",
    "comma_clause_count",
    "avg_word_len",
)

FEATURE_LABELS_VI: tuple[str, ...] = (
    "Độ trùng từ với luật",
    "Độ dài câu (số từ)",
    "Cụm từ hành chính/AI",
    "Nhắc Điều/Khoản/Luật",
    "Đại từ & khẩu ngữ",
    "Hỏi trực diện hậu quả",
    "Số mệnh đề (dấu phẩy)",
    "Độ dài từ trung bình",
)

# Các cụm từ mang dấu ấn văn bản hành chính / khuôn mẫu AI
BUREAUCRATIC_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\btheo quy định\b",
        r"\bcăn cứ\b",
        r"\bhành vi vi phạm\b",
        r"\btrách nhiệm pháp lý\b",
        r"\bđược quy định\b",
        r"\bquy định hiện hành\b",
        r"\bcơ quan có thẩm quyền\b",
        r"\bxử phạt vi phạm hành chính\b",
        r"\bchủ thể\b",
        r"\bđối tượng áp dụng\b",
        r"\bthẩm quyền giải quyết\b",
        r"\bquy phạm pháp luật\b",
        r"\bthực hiện hành vi\b",
        r"\bxin hỏi\b",
    )
)

STATUTE_REF_RE = re.compile(
    r"(\bđiều\s+\d+|\bkhoản\s+\d+|\bnghị định\s+\d+|\bbộ luật\b|\bluật\s+[a-zà-ỹ]+\s+20\d{2}|\b\d+/\d{4}/(?:qh|nđ))",
    re.IGNORECASE,
)

COLLOQUIAL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\btôi\b",
        r"\bmình\b",
        r"\bem\b",
        r"\banh\s+(?:ấy|ta|kia|a)\b",
        r"\bchị\s+(?:ấy|ta|kia)\b",
        r"\bông\s+(?:ấy|kia|ta|hàng xóm)\b",
        r"\bbà\s+(?:ấy|kia|ta)\b",
        r"\bchú\s+tôi\b",
        r"\bbạn\s+tôi\b",
        r"\bnhà\s+tôi\b",
        r"\bcông an\b",
        r"\bbằng lái\b",
        r"\bbị sao\b",
        r"\bbị gì\b",
        r"\bcó sao\b",
        r"\bthì sao\b",
        r"\blàm sao\b",
        r"\bđược không\b",
        r"\bđc\b",
        r"\bko\b",
        r"\bk\s+\w+",
        r"\bmấy\s+(?:năm|tháng|ngày|triệu)\b",
        r"\bbao lâu\b",
    )
)

DIRECT_INTENT_RE = re.compile(
    r"(\bbị gì\b|\bbị sao\b|\bđi tù\b|\bphạt bao nhiêu\b|\bphạt mấy\b|\bphạt gì\b|"
    r"\bxử sao\b|\bxử lý sao\b|\bxử lý thế nào\b|\bmấy năm\b|\bmấy ngày\b|\bbao lâu\b|"
    r"\bcó bị\b|\bcó được\b|\bcó phải\b|\bđược không\b|\bcó sao không\b)",
    re.IGNORECASE,
)


def compute_lexical_overlap(question: str, law_text: str) -> float:
    """Tính tỷ lệ token nội dung của câu hỏi xuất hiện trong văn bản luật nguồn."""
    q_toks = set(tokenize_vietnamese_legal(question))
    if not q_toks or not (law_text or "").strip():
        return 0.45  # Giá trị trung tính khi không truyền văn bản nguồn
    l_toks = set(tokenize_vietnamese_legal(law_text))
    if not l_toks:
        return 0.45
    return round(len(q_toks & l_toks) / max(1, len(q_toks)), 4)


def extract_features(question: str, law_text: str = "") -> dict[str, float]:
    """Trích xuất 8 đặc trưng định lượng phản ánh mức độ giống giọng người thật."""
    q = (question or "").strip()
    words = [w for w in re.split(r"\s+", q) if w]
    word_count = float(len(words))
    clean_words = [re.sub(r"[^\wà-ỹÀ-Ỹ]", "", w) for w in words]
    clean_words = [w for w in clean_words if w]
    avg_word_len = float(sum(len(w) for w in clean_words) / max(1, len(clean_words)))

    overlap = compute_lexical_overlap(q, law_text)
    bureaucratic = float(sum(1 for pat in BUREAUCRATIC_PATTERNS if pat.search(q)))
    has_statute = 1.0 if STATUTE_REF_RE.search(q) else 0.0
    colloquial_cnt = float(sum(1 for pat in COLLOQUIAL_PATTERNS if pat.search(q)))
    direct_intent = 1.0 if DIRECT_INTENT_RE.search(q) else 0.0
    comma_cnt = float(q.count(",") + q.count(";"))

    return {
        "lexical_overlap_to_law": overlap,
        "word_count": word_count,
        "bureaucratic_density": bureaucratic,
        "has_statute_ref": has_statute,
        "colloquial_pronoun_count": colloquial_cnt,
        "direct_consequence_intent": direct_intent,
        "comma_clause_count": comma_cnt,
        "avg_word_len": round(avg_word_len, 3),
    }


def feature_dict_to_vector(feat: dict[str, float]) -> np.ndarray:
    return np.array([feat[name] for name in FEATURE_NAMES], dtype=np.float32)


def build_training_corpus(
    *,
    dataset_dir: Path = DATASET_DIR,
    kb_path: Path = KB_PATH,
    triage_path: Path = DEFAULT_TRIAGE_REPORT,
    extra_human_jsonl: Optional[Path] = None,
    extra_limit: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Tổng hợp tập đối chứng huấn luyện Decision Tree:
    - Nhãn 1 (Human): 67 câu thật từ 6 cộng tác viên (train `human_authored` + `test_real` + `style_exemplars`)
      cộng thêm các câu cộng đồng thật nếu truyền `extra_human_jsonl` ở v3 Stage 1/2.
    - Nhãn 0 (AI/Formal): Câu synthetic chuẩn/hàn lâm từ `train.jsonl` (tỷ lệ tối đa 2:1 so với lớp Human).
    """
    kb_map = {str(r["chunk_id"]): str(r.get("raw_text") or "") for r in load_jsonl(kb_path)}
    train_rows = load_jsonl(dataset_dir / "train.jsonl")
    test_real_rows = load_jsonl(dataset_dir / "test_real_queries.jsonl")

    human_samples: list[dict] = []
    seen_q: set[str] = set()

    def _add_human(q: str, law_text: str, source: str) -> None:
        q_clean = (q or "").strip()
        if not q_clean or q_clean.lower() in seen_q:
            return
        seen_q.add(q_clean.lower())
        human_samples.append({"question": q_clean, "law_text": law_text, "label": 1, "source": source})

    for r in train_rows:
        if r.get("query_origin") == "human_authored":
            ev_txt = " ".join(kb_map.get(cid, "") for cid in (r.get("evidence_chunk_ids") or [r.get("chunk_id")]))
            _add_human(str(r.get("question") or ""), ev_txt, "train_human_authored")

    for r in test_real_rows:
        ev_txt = " ".join(kb_map.get(cid, "") for cid in (r.get("evidence_chunk_ids") or [r.get("chunk_id")]))
        _add_human(str(r.get("question") or ""), ev_txt, "test_real_human")

    if triage_path.exists():
        triage = json.loads(triage_path.read_text(encoding="utf-8"))
        for ex in triage.get("style_exemplars_only") or []:
            _add_human(str(ex.get("question") or ""), "", "triage_style_exemplar")

    if extra_human_jsonl and extra_human_jsonl.exists():
        extra_rows = load_jsonl(extra_human_jsonl)
        if extra_limit > 0:
            extra_rows = extra_rows[:extra_limit]
        for r in extra_rows:
            # Nếu câu có top3_bm25 từ bước crawl công khai, dùng văn bản của Top-1 BM25 để tính lexical_overlap thực tế
            ev_ids = r.get("evidence_chunk_ids") or [
                h.get("chunk_id") for h in (r.get("top3_bm25") or [])[:1] if h.get("chunk_id")
            ]
            ev_txt = " ".join(kb_map.get(str(cid), "") for cid in ev_ids)
            _add_human(str(r.get("question") or ""), ev_txt, f"extra_public_{r.get('source_kind', 'human')}")

    # Lớp 0: Lấy mẫu đối chứng synthetic hàn lâm / formal_lookup / overlap cao
    rng = random.Random(seed)
    formal_pool: list[dict] = []
    high_overlap_pool: list[dict] = []
    for r in train_rows:
        if r.get("query_origin") != "synthetic":
            continue
        q = str(r.get("question") or "").strip()
        if not q or q.lower() in seen_q:
            continue
        ev_txt = " ".join(kb_map.get(cid, "") for cid in (r.get("evidence_chunk_ids") or [r.get("chunk_id")]))
        item = {"question": q, "law_text": ev_txt, "label": 0, "source": f"synthetic_{r.get('query_style', '')}"}
        if r.get("query_style") == "formal_lookup":
            formal_pool.append(item)
        elif float(r.get("lexical_overlap") or 0.0) >= 0.62:
            high_overlap_pool.append(item)

    rng.shuffle(formal_pool)
    rng.shuffle(high_overlap_pool)
    target_neg = min(len(formal_pool) + len(high_overlap_pool), max(120, len(human_samples) * 2))
    n_formal = min(len(formal_pool), target_neg // 2)
    n_high = min(len(high_overlap_pool), target_neg - n_formal)
    neg_samples = formal_pool[:n_formal] + high_overlap_pool[:n_high]

    all_samples = human_samples + neg_samples
    rng.shuffle(all_samples)

    X = np.stack([feature_dict_to_vector(extract_features(s["question"], s["law_text"])) for s in all_samples])
    y = np.array([s["label"] for s in all_samples], dtype=np.int32)
    return X, y, all_samples


def train_and_export_verifier(
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    extra_human_jsonl: Optional[Path] = None,
    extra_limit: int = 0,
    max_depth: int = 4,
    min_samples_leaf: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Huấn luyện Decision Tree với 5-fold Stratified CV và xuất 2 biểu đồ chất lượng cao cho báo cáo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

    X, y, samples = build_training_corpus(
        extra_human_jsonl=extra_human_jsonl,
        extra_limit=extra_limit,
        seed=seed,
    )
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=seed,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]
    oof_preds = (oof_probs >= 0.5).astype(int)

    cm = confusion_matrix(y, oof_preds)
    metrics = {
        "n_total": int(len(y)),
        "n_human_pos": n_pos,
        "n_ai_formal_neg": n_neg,
        "cv_folds": 5,
        "cv_accuracy": round(float(accuracy_score(y, oof_preds)), 4),
        "cv_precision": round(float(precision_score(y, oof_preds, zero_division=0)), 4),
        "cv_recall": round(float(recall_score(y, oof_preds, zero_division=0)), 4),
        "cv_f1": round(float(f1_score(y, oof_preds, zero_division=0)), 4),
        "cv_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "confusion_matrix": cm.tolist(),
    }

    # Fit model chính thức trên toàn bộ tập đối chứng
    clf.fit(X, y)
    importances = {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, clf.feature_importances_)}
    tree_rules = export_text(clf, feature_names=list(FEATURE_NAMES))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump({"model": clf, "feature_names": FEATURE_NAMES, "metrics": metrics}, f)

    # Xuất biểu đồ 1: Sơ đồ cây quyết định trực quan
    assets_dir.mkdir(parents=True, exist_ok=True)
    tree_img = assets_dir / "human_verifier_decision_tree.png"
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(
        clf,
        feature_names=list(FEATURE_LABELS_VI),
        class_names=["AI / Formal", "Human-like"],
        filled=True,
        rounded=True,
        proportion=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        f"Decision Tree Human-Likeness Verifier (5-Fold CV F1={metrics['cv_f1']:.3f} | ROC-AUC={metrics['cv_roc_auc']:.3f})",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    fig.savefig(tree_img, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Xuất biểu đồ 2: Feature Importance + Confusion Matrix 5-Fold CV
    fi_img = assets_dir / "human_verifier_feature_importance.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    order = np.argsort(clf.feature_importances_)
    ax1.barh([FEATURE_LABELS_VI[i] for i in order], clf.feature_importances_[order], color="#2563eb", alpha=0.88)
    ax1.set_xlabel("Độ quan trọng (Gini Importance)")
    ax1.set_title("Tầm quan trọng của 8 Đặc trưng Giọng Người", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)

    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Dự đoán: AI/Formal", "Dự đoán: Human"])
    ax2.set_yticklabels(["Thực tế: AI/Formal", "Thực tế: Human"])
    ax2.set_title("Ma trận nhầm lẫn (5-Fold Stratified CV)", fontweight="bold")
    for r_i in range(2):
        for c_i in range(2):
            val = cm[r_i, c_i]
            color = "white" if val > cm.max() / 2 else "#0f172a"
            ax2.text(c_i, r_i, str(val), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fi_img, dpi=200, bbox_inches="tight")
    plt.close(fig)

    report = {
        "metrics": metrics,
        "feature_importances": importances,
        "tree_rules_text": tree_rules,
        "artifacts": {
            "model_path": str(model_path),
            "tree_image": str(tree_img),
            "feature_importance_image": str(fi_img),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Tầng 2: Hybrid Human-Likeness Verifier (Decision Tree + Gemini Critic Agent)
# ---------------------------------------------------------------------------
class CriticVerdict(BaseModel):
    naturalness_score: int = Field(..., ge=1, le=5, description="Điểm tự nhiên giọng người Việt từ 1 (rất máy móc) đến 5 (rất đời thường).")
    critique: str = Field(..., description="Nhận xét ngắn gọn lỗi 'mùi AI/hành chính' nếu có.")
    rewritten_question: str = Field(..., description="Câu hỏi đã viết lại ngắn gọn, đời thường nhưng giữ nguyên 100% ý hỏi pháp lý.")


class HybridHumanLikenessVerifier:
    """Bộ kiểm định lai: Tầng 1 Decision Tree lọc nhanh CPU -> Tầng 2 Critic Agent sửa vùng xám."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        *,
        pass_threshold: float = 0.70,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Chua co Decision Tree tai {model_path}. Hay chay: python src/v3_upgrade/human_likeness_verifier.py --train-tree"
            )
        with model_path.open("rb") as f:
            payload = pickle.load(f)
        self.clf = payload["model"]
        self.pass_threshold = pass_threshold
        self.gemini_model = gemini_model
        self._client = None

    def score_question(self, question: str, law_text: str = "") -> tuple[float, dict[str, float]]:
        feat = extract_features(question, law_text)
        vec = feature_dict_to_vector(feat).reshape(1, -1)
        prob = float(self.clf.predict_proba(vec)[0][1])
        # Chống reward hacking: câu trích thẳng số Điều/Nghị định hoặc dày cụm hành chính
        # sẽ bị giới hạn trần xác suất Human-like để Tầng 2 Critic Agent bắt buộc viết lại.
        if feat["has_statute_ref"] >= 1.0 or feat["bureaucratic_density"] >= 2.0:
            prob = min(prob, 0.35)
        elif feat["bureaucratic_density"] >= 1.0:
            prob = min(prob, 0.55)
        return round(prob, 4), feat

    def _ensure_gemini_client(self):
        if self._client is None:
            load_env_file(ENV_FILE)
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("Thieu GEMINI_API_KEY trong .env de chay Tang 2 Critic Agent.")
            from google import genai

            self._client = genai.Client(api_key=api_key)
        return self._client

    def _call_critic_agent(self, question: str, feat: dict[str, float]) -> CriticVerdict:
        from google.genai import types

        client = self._ensure_gemini_client()
        prompt = (
            "Bạn là chuyên gia ngôn ngữ học tiếng Việt kiểm định độ tự nhiên của câu hỏi pháp lý đời thường.\n"
            f"Câu hỏi cần đánh giá: \"{question}\"\n"
            f"Chỉ số Tầng 1 (Decision Tree): overlap_với_luật={feat['lexical_overlap_to_law']:.2f}, "
            f"số_từ={int(feat['word_count'])}, cụm_hành_chính={int(feat['bureaucratic_density'])}, "
            f"nhắc_số_điều={int(feat['has_statute_ref'])}.\n"
            "Yêu cầu:\n"
            "1. Chấm điểm naturalness_score (1..5): 4-5 là giống người Việt hỏi thật trên diễn đàn/đời thường; 1-3 là còn mùi AI/hành chính.\n"
            "2. Viết lại `rewritten_question` sao cho NGẮN GỌN (7-20 từ), TỰ NHIÊN như người dân hỏi thật "
            "(bỏ cụm 'theo quy định của pháp luật', bỏ số Điều/Khoản, dùng cách hỏi trực diện như 'bị gì', 'bị phạt sao', 'đi tù không'...), "
            "NHƯNG GIỮ NGUYÊN 100% hành vi/tình huống pháp lý gốc."
        )
        candidates = [self.gemini_model] + [m for m in GEMINI_FALLBACK_MODELS if m != self.gemini_model]
        last_err: Optional[Exception] = None
        for cand in candidates:
            try:
                resp = client.models.generate_content(
                    model=cand,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=CriticVerdict,
                        temperature=0.3,
                    ),
                )
                return CriticVerdict.model_validate_json(resp.text)
            except Exception as exc:
                last_err = exc
                time.sleep(1.0)
        raise RuntimeError(f"Critic Agent that bai tren tat ca model: {last_err}")

    def verify_and_refine(
        self,
        question: str,
        law_text: str = "",
        *,
        use_critic: bool = False,
        max_rounds: int = 2,
    ) -> dict[str, Any]:
        """Kiểm định 1 câu hỏi qua Tầng 1 Decision Tree và tùy chọn tinh chỉnh bằng Tầng 2 Critic Agent."""
        best_q = question.strip()
        best_p, best_feat = self.score_question(best_q, law_text)
        history = [{"round": 0, "question": best_q, "p_human": best_p}]

        if best_p >= self.pass_threshold or not use_critic:
            return {
                "question": best_q,
                "p_human": best_p,
                "passed": best_p >= self.pass_threshold,
                "tier_used": "tier1_decision_tree",
                "features": best_feat,
                "history": history,
            }

        cur_q, cur_p, cur_feat = best_q, best_p, best_feat
        for r_idx in range(1, max_rounds + 1):
            verdict = self._call_critic_agent(cur_q, cur_feat)
            cand_q = verdict.rewritten_question.strip()
            cand_p, cand_feat = self.score_question(cand_q, law_text)
            history.append(
                {
                    "round": r_idx,
                    "question": cand_q,
                    "p_human": cand_p,
                    "critic_score": verdict.naturalness_score,
                    "critique": verdict.critique,
                }
            )
            if cand_p >= best_p:
                best_q, best_p, best_feat = cand_q, cand_p, cand_feat
            cur_q, cur_p, cur_feat = cand_q, cand_p, cand_feat
            if best_p >= self.pass_threshold or verdict.naturalness_score >= 4:
                break

        return {
            "question": best_q,
            "p_human": best_p,
            "passed": best_p >= self.pass_threshold,
            "tier_used": "tier2_critic_agent",
            "features": best_feat,
            "history": history,
        }


def audit_dataset_v2(model_path: Path = DEFAULT_MODEL_PATH, logger=None) -> dict[str, Any]:
    """Đo phân bố điểm Human-Likeness của toàn bộ tập train & test v2.1 hiện tại để làm mốc so sánh."""
    verifier = HybridHumanLikenessVerifier(model_path=model_path)
    kb_map = {str(r["chunk_id"]): str(r.get("raw_text") or "") for r in load_jsonl(KB_PATH)}
    summary: dict[str, Any] = {}
    for split_name in ("train.jsonl", "test.jsonl", "test_real_queries.jsonl", "test_multihop.jsonl"):
        rows = load_jsonl(DATASET_DIR / split_name)
        probs = []
        for r in rows:
            ev_txt = " ".join(kb_map.get(cid, "") for cid in (r.get("evidence_chunk_ids") or [r.get("chunk_id")]))
            p, _ = verifier.score_question(str(r.get("question") or ""), ev_txt)
            probs.append(p)
        arr = np.array(probs, dtype=np.float32)
        summary[split_name] = {
            "count": len(probs),
            "mean_p_human": round(float(arr.mean()), 4),
            "pass_rate_ge_070": round(float((arr >= 0.70).mean()), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
        }
        if logger:
            s = summary[split_name]
            logger.info(
                "  %-24s | n=%4d | mean_p_human=%.3f | pass(>=0.70)=%.1f%%",
                split_name,
                s["count"],
                s["mean_p_human"],
                s["pass_rate_ge_070"] * 100.0,
            )
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Dataset v3.0 — Hybrid Human-Likeness Verifier")
    parser.add_argument("--train-tree", action="store_true", help="Huấn luyện Decision Tree + 5-fold CV & xuất biểu đồ")
    parser.add_argument("--audit-v2", action="store_true", help="Đo phân bố điểm Human-Likeness trên Dataset v2.1")
    parser.add_argument("--extra-human-jsonl", type=Path, default=None, help="Tập câu hỏi thật bổ sung (v3 Stage 1)")
    parser.add_argument("--extra-limit", type=int, default=0, help="Giới hạn số câu công khai bổ sung để cân bằng 2 nguồn (0 = lấy hết)")
    parser.add_argument("--score-query", type=str, default=None, help="Chấm thử nhanh 1 câu hỏi bất kỳ")
    args = parser.parse_args(argv)

    logger = setup_logging("human_likeness_verifier")
    if args.train_tree:
        rep = train_and_export_verifier(
            extra_human_jsonl=args.extra_human_jsonl,
            extra_limit=args.extra_limit,
        )
        m = rep["metrics"]
        logger.info(
            "[TREE TRAINED] n=%d (human=%d, ai=%d) | 5-Fold CV Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | ROC-AUC=%.4f",
            m["n_total"],
            m["n_human_pos"],
            m["n_ai_formal_neg"],
            m["cv_accuracy"],
            m["cv_precision"],
            m["cv_recall"],
            m["cv_f1"],
            m["cv_roc_auc"],
        )
        logger.info("Feature importances: %s", rep["feature_importances"])
        logger.info("Saved tree image -> %s", rep["artifacts"]["tree_image"])
        logger.info("Saved FI+CM image -> %s", rep["artifacts"]["feature_importance_image"])

    if args.audit_v2:
        logger.info("=== AUDIT HUMAN-LIKENESS SCORE TREN DATASET v2.1 ===")
        audit_dataset_v2(logger=logger)

    if args.score_query:
        v = HybridHumanLikenessVerifier()
        p, feat = v.score_question(args.score_query)
        print(f"Query: {args.score_query}\np_human={p:.4f} | features={feat}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
