"""
Reviewer item P1 - explain the apparent anomaly in Figure 2:
Vision-only AUC = 1.000 vs recall = 0.74 in Table 4.

The two numbers are *not* contradictory once we look at the operating
point. AUC = 1.000 means the score ranks all positives above all negatives
*at the right threshold*; recall = 0.74 reports the recall at the FIXED
DCS alert threshold tau = 55 (DCS_ALERT_THRESHOLD in config.py). If the
distribution of vision_score is compressed, a perfect separator can still
have many positives sitting just below tau = 55.

This script reproduces the Vision-only score on a freshly simulated
2,000-event batch (mirroring exp3/run_exp3_full.py and exp4/testbed.py),
and reports:

  - AUC of vision_score vs threat
  - recall at tau = 55 (current paper threshold)
  - smallest tau achieving recall = 1.0 (Vision-only)
  - tau* maximising Youden's J = TPR - FPR

It writes results/exp_revision/roc_diagnostic.csv and a small explanatory
plot results/exp_revision/roc_vs_threshold.png.

This is a *simulation study* diagnostic: numbers come from the same
parametric simulator used in E3.

Run: python tools/roc_diagnostic.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_auc_score, roc_curve

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import DCS_ALERT_THRESHOLD, ROOT  # noqa: E402

OUT_DIR = ROOT / "results" / "exp_revision"
N_EVENTS = 2000
RNG_SEED = 42
TAU_PAPER = float(DCS_ALERT_THRESHOLD)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-9)


def _vision_probs(threat: bool, rng: np.random.Generator) -> np.ndarray:
    logits = rng.normal(0.0, 0.35, size=6)
    if threat:
        logits[0] += rng.uniform(1.8, 3.2)
        logits[4] += rng.uniform(0.4, 1.2)
    else:
        logits[5] += rng.uniform(1.2, 2.4)
        logits[1] += rng.uniform(0.2, 0.9)
    if rng.random() < 0.12:
        logits += rng.normal(0, 0.6, size=logits.shape)
    return _softmax(logits)


def _vision_score(vp: np.ndarray, w_corvid: float = 0.85) -> float:
    return float(100.0 * max(vp[0], vp[4] * w_corvid))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    y, scores = [], []
    for _ in range(N_EVENTS):
        threat = rng.random() < 0.42
        vp = _vision_probs(threat, rng)
        y.append(int(threat))
        scores.append(_vision_score(vp))
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)

    auc_score = float(roc_auc_score(y, scores))
    fpr, tpr, thr = roc_curve(y, scores)
    auc_check = float(auc(fpr, tpr))

    pred_paper = (scores > TAU_PAPER).astype(np.int64)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    tp_paper = int(np.sum((y == 1) & (pred_paper == 1)))
    fn_paper = int(np.sum((y == 1) & (pred_paper == 0)))
    fp_paper = int(np.sum((y == 0) & (pred_paper == 1)))
    recall_at_tau = tp_paper / max(pos, 1)
    far_at_tau = fp_paper / max(neg, 1)

    pos_scores = np.sort(scores[y == 1])
    smallest_tau_recall_1 = float(pos_scores[0]) if pos > 0 else float("nan")

    j_stat = tpr - fpr
    j_idx = int(np.argmax(j_stat))
    tau_youden = float(thr[j_idx])
    tpr_at_youden = float(tpr[j_idx])
    fpr_at_youden = float(fpr[j_idx])

    rows = [
        {"metric": "n_events", "value": N_EVENTS},
        {"metric": "n_positive", "value": pos},
        {"metric": "n_negative", "value": neg},
        {"metric": "AUC (sklearn)", "value": round(auc_score, 6)},
        {"metric": "AUC (trapz)", "value": round(auc_check, 6)},
        {"metric": "tau_paper", "value": TAU_PAPER},
        {"metric": "recall @ tau_paper", "value": round(recall_at_tau, 4)},
        {"metric": "FAR @ tau_paper", "value": round(far_at_tau, 4)},
        {"metric": "smallest tau s.t. recall=1.0", "value": round(smallest_tau_recall_1, 4)},
        {"metric": "tau* (Youden)", "value": round(tau_youden, 4)},
        {"metric": "TPR @ tau*", "value": round(tpr_at_youden, 4)},
        {"metric": "FPR @ tau*", "value": round(fpr_at_youden, 4)},
    ]
    csv_path = OUT_DIR / "roc_diagnostic.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "value"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1, ax2 = axes
    ax1.plot(fpr, tpr, color="#3b82f6", lw=2, label=f"Vision-only ROC (AUC={auc_score:.3f})")
    ax1.scatter([fpr_at_youden], [tpr_at_youden], color="#10b981", zorder=5,
                label=f"Youden tau*={tau_youden:.1f}")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title("Vision-only ROC (simulation study)")
    ax1.legend(fontsize=10, loc="lower right")
    ax1.grid(alpha=0.3)

    bins = np.linspace(0, 100, 51)
    ax2.hist(scores[y == 1], bins=bins, alpha=0.55, color="#ef4444", label="Threat (positive)")
    ax2.hist(scores[y == 0], bins=bins, alpha=0.55, color="#3b82f6", label="No threat (negative)")
    ax2.axvline(TAU_PAPER, color="#0f172a", lw=2, ls="--",
                label=f"Paper tau = {TAU_PAPER:.0f}")
    ax2.axvline(tau_youden, color="#10b981", lw=2, ls=":",
                label=f"Youden tau* = {tau_youden:.1f}")
    ax2.set_xlabel("Vision score (0-100)")
    ax2.set_ylabel("Count")
    ax2.set_title("Score distribution: AUC=1 with sub-1 recall@tau")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    png_path = OUT_DIR / "roc_vs_threshold.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png_path}")

    print("\nDiagnostic summary")
    print("-" * 60)
    for r in rows:
        print(f"  {r['metric']:<32}  {r['value']}")
    print()
    print("Interpretation:")
    print(f"  AUC = {auc_score:.4f} (Vision-only ranks positives above negatives)")
    print(f"  Recall at the paper threshold tau={TAU_PAPER:.0f} is "
          f"{recall_at_tau:.4f}: many positives sit BELOW tau and are missed.")
    print(f"  Recall = 1.0 is achievable at tau <= {smallest_tau_recall_1:.2f},")
    print(f"  and Youden-optimal threshold is tau* = {tau_youden:.2f}.")


if __name__ == "__main__":
    main()
