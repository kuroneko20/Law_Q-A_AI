"""
Chặng 3 (Bước 5): Vẽ 3 biểu đồ nghiên cứu 300 DPI phục vụ Báo cáo Ablation Study
(`Base Qwen2.5-7B` vs `RAFT v2.1` vs `RAFT v3.0`) vào `docs/assets/`.

Ví dụ sử dụng:
  # 1. Smoke-test vẽ thử bằng dữ liệu giả lập vào thư mục tạm:
  python src/eval/plot_ablation_v3.py --smoke-test

  # 2. Vẽ biểu đồ chính thức từ `data/eval/stage9_v3_ablation_report.json`:
  python src/eval/plot_ablation_v3.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_REPORT_JSON = BASE_DIR / "data" / "eval" / "stage9_v3_ablation_report.json"
DEFAULT_ASSETS_DIR = BASE_DIR / "docs" / "assets"


def _pct(rep: Optional[dict], path: list[str]) -> float:
    cur: Any = rep
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return 0.0
        cur = cur[k]
    return float(cur) * 100.0 if isinstance(cur, (int, float)) else 0.0


def generate_ablation_charts(
    report: dict[str, Any],
    *,
    out_dir: Path,
    log_v21_path: Optional[Path] = None,
    log_v3_path: Optional[Path] = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_rep = report.get("base_qwen25") or {}
    v21_rep = report.get("raft_v21") or {}
    v3_rep = report.get("raft_v3") or {}
    generated: list[Path] = []

    # 1. Biểu đồ 1: Main Ablation Metrics
    metrics = [
        ("Yes/No F1\n(test hit)", ["splits", "test", "yes_no_full_hit", "macro_f1"]),
        ("Numeric Fact\n(test hit)", ["splits", "test", "numeric_full_hit", "factuality"]),
        ("Exact Cite+Yr\n(test hit)", ["splits", "test", "citation_full_hit", "exact_statute_year_acc"]),
        ("Broad Sanction\nCompleteness", ["splits", "test_broad_sanction", "broad_completeness_full_hit"]),
        ("External OOD\nExact Cite", ["splits", "test_ood_external", "citation_full_hit", "exact_statute_year_acc"]),
    ]
    labels = [m[0] for m in metrics]
    b_vals = [_pct(base_rep, m[1]) for m in metrics]
    v21_vals = [_pct(v21_rep, m[1]) for m in metrics]
    v3_vals = [_pct(v3_rep, m[1]) for m in metrics]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    r1 = ax.bar(x - w, b_vals, w, label="Base Qwen2.5-7B", color="#94a3b8")
    r2 = ax.bar(x, v21_vals, w, label="RAFT v2.1 (Baseline)", color="#3b82f6")
    r3 = ax.bar(x + w, v3_vals, w, label="RAFT v3.0 (Update)", color="#10b981")
    ax.set_ylabel("Score (%)")
    ax.set_title("Ablation Study: Base Qwen2.5-7B vs RAFT v2.1 vs RAFT v3.0")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars in (r1, r2, r3):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    p1 = out_dir / "stage9_ablation_main_metrics.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # 2. Biểu đồ 2: Over-Refusal vs True Abstention (Calibration 16% -> 10%)
    abs_key = "test_abstention_v3" if "test_abstention_v3" in (v3_rep.get("splits") or {}) else "test_abstention"
    real_key = "test_real_v3_combined" if "test_real_v3_combined" in (v3_rep.get("splits") or {}) else "test_real_clean"
    trade_metrics = [
        ("True Abstention ↑\n(Out-of-Scope)", ["splits", abs_key, "true_abstention_rate"]),
        ("False Refusal ↓\n(test full-hit)", ["splits", "test", "false_refusal_rate_on_full_hit"]),
        ("False Refusal ↓\n(test_real full-hit)", ["splits", real_key, "false_refusal_rate_on_full_hit"]),
    ]
    x2 = np.arange(len(trade_metrics))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x2 - w, [_pct(base_rep, m[1]) for m in trade_metrics], w, label="Base Qwen2.5-7B", color="#94a3b8")
    ax.bar(x2, [_pct(v21_rep, m[1]) for m in trade_metrics], w, label="RAFT v2.1 (16% Abstention)", color="#f59e0b")
    ax.bar(x2 + w, [_pct(v3_rep, m[1]) for m in trade_metrics], w, label="RAFT v3.0 (10% Calibrated)", color="#10b981")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Safety vs Over-Refusal Trade-off (Abstention Calibration 16% -> 10%)")
    ax.set_xticks(x2)
    ax.set_xticklabels([m[0] for m in trade_metrics])
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    p2 = out_dir / "stage9_overrefusal_vs_abstention.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # 3. Biểu đồ 3: OOD Breakdown & Eval Loss Curve v2.1 vs v3.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ood_items = [
        ("All OOD", ["splits", "test_ood_external", "citation_full_hit", "exact_statute_year_acc"]),
        ("Unseen-Art OOD", ["splits", "test_ood_unseen_article", "citation_full_hit", "exact_statute_year_acc"]),
    ]
    x3 = np.arange(len(ood_items))
    ax1.bar(x3 - w, [_pct(base_rep, m[1]) for m in ood_items], w, label="Base", color="#94a3b8")
    ax1.bar(x3, [_pct(v21_rep, m[1]) for m in ood_items], w, label="RAFT v2.1", color="#3b82f6")
    ax1.bar(x3 + w, [_pct(v3_rep, m[1]) for m in ood_items], w, label="RAFT v3.0", color="#10b981")
    ax1.set_xticks(x3)
    ax1.set_xticklabels([m[0] for m in ood_items])
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Exact Statute+Year (%)")
    ax1.set_title("External OOD Benchmark (Zalo + ALQAC)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    plotted_loss = False
    for lbl, lp, col in (("RAFT v2.1", log_v21_path, "#3b82f6"), ("RAFT v3.0", log_v3_path, "#10b981")):
        if lp and lp.exists():
            hist = json.loads(lp.read_text(encoding="utf-8"))
            steps = [x["step"] for x in hist if "eval_loss" in x]
            losses = [x["eval_loss"] for x in hist if "eval_loss" in x]
            if steps:
                ax2.plot(steps, losses, "o-", label=lbl, color=col)
                plotted_loss = True
    if not plotted_loss:
        ax2.text(0.5, 0.5, "Chua co training_log_history_v3.json", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_title("Validation Loss Curve (v2.1 vs v3.0)")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Eval Loss")
    ax2.grid(True, alpha=0.3)
    if plotted_loss:
        ax2.legend()

    p3 = out_dir / "stage9_ood_and_loss_comparison.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(p3)
    return generated


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chặng 3: Vẽ biểu đồ Ablation Study 300 DPI")
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--log-v21", type=Path, default=BASE_DIR / "models" / "training_log_history.json")
    parser.add_argument("--log-v3", type=Path, default=BASE_DIR / "models" / "training_log_history_v3.json")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke_test:
        dummy = {
            "base_qwen25": {"splits": {"test": {"yes_no_full_hit": {"macro_f1": 0.79}, "numeric_full_hit": {"factuality": 0.70}, "citation_full_hit": {"exact_statute_year_acc": 0.91}, "false_refusal_rate_on_full_hit": 0.01}, "test_real_clean": {"false_refusal_rate_on_full_hit": 0.0}, "test_broad_sanction": {"broad_completeness_full_hit": 0.55}, "test_ood_external": {"citation_full_hit": {"exact_statute_year_acc": 0.78}}, "test_abstention_v3": {"true_abstention_rate": 0.50}}},
            "raft_v21": {"splits": {"test": {"yes_no_full_hit": {"macro_f1": 0.89}, "numeric_full_hit": {"factuality": 0.86}, "citation_full_hit": {"exact_statute_year_acc": 0.89}, "false_refusal_rate_on_full_hit": 0.05}, "test_real_clean": {"false_refusal_rate_on_full_hit": 0.40}, "test_broad_sanction": {"broad_completeness_full_hit": 0.62}, "test_ood_external": {"citation_full_hit": {"exact_statute_year_acc": 0.82}}, "test_abstention_v3": {"true_abstention_rate": 0.98}}},
            "raft_v3": {"splits": {"test": {"yes_no_full_hit": {"macro_f1": 0.91}, "numeric_full_hit": {"factuality": 0.91}, "citation_full_hit": {"exact_statute_year_acc": 0.92}, "false_refusal_rate_on_full_hit": 0.02}, "test_real_clean": {"false_refusal_rate_on_full_hit": 0.08}, "test_broad_sanction": {"broad_completeness_full_hit": 0.88}, "test_ood_external": {"citation_full_hit": {"exact_statute_year_acc": 0.89}}, "test_abstention_v3": {"true_abstention_rate": 0.97}}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            outs = generate_ablation_charts(dummy, out_dir=Path(tmp))
            assert len(outs) == 3 and all(p.exists() and p.stat().st_size > 1000 for p in outs)
            print("SMOKE-TEST PASS! Generated 3 PNGs:", [p.name for p in outs])
        return 0

    report = json.loads(args.report_json.read_text(encoding="utf-8"))
    outs = generate_ablation_charts(report, out_dir=args.out_dir, log_v21_path=args.log_v21, log_v3_path=args.log_v3)
    print("Generated charts:", [str(p) for p in outs])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
