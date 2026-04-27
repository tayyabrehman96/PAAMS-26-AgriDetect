"""
Reviewer item P2 - ablate the two engineering heuristics in the DCS:

  1. The corvid discount w in v = 100 * max(p_boar, w * p_crow).
     Paper uses w = 0.85 without justification.

  2. The DCS alert threshold tau used in modes A, B, C.
     Paper uses tau = 55 as 'default'.

We sweep tau in {35, 45, 55, 65, 75} x w in {0.5, 0.7, 0.85, 1.0} and
report Vision-only (mode A) precision / recall / F1 / FAR for each
(tau, w) pair on a fresh 2000-event simulation. We also save a
precision-recall curve for Vision-only with w = 0.85 (the paper choice)
to motivate the threshold pick.

Outputs (under results/exp_revision/):
  - ablation_tau_corvid.csv          full grid
  - PR_curve_vision.png              precision-recall curve, mode A
  - heatmap_tau_corvid.png           F1 heatmap on the (tau, w) grid

This is a *simulation study* ablation - no field data.

Run: python tools/ablate_threshold_corvid.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import ROOT  # noqa: E402

OUT_DIR = ROOT / "results" / "exp_revision"
N_EVENTS = 2000
RNG_SEED = 42

TAU_GRID = [35, 45, 55, 65, 75]
W_GRID = [0.5, 0.7, 0.85, 1.0]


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


def _far(y: np.ndarray, pred: np.ndarray) -> float:
    mask = y == 0
    if not np.any(mask):
        return 0.0
    return float(np.sum(pred[mask]) / np.sum(mask))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    y, vps = [], []
    for _ in range(N_EVENTS):
        threat = rng.random() < 0.42
        vp = _vision_probs(threat, rng)
        y.append(int(threat))
        vps.append(vp)
    y = np.asarray(y, dtype=np.int64)
    vps = np.asarray(vps, dtype=np.float64)

    rows: list[dict] = []
    f1_grid = np.zeros((len(W_GRID), len(TAU_GRID)), dtype=np.float64)
    for i, w in enumerate(W_GRID):
        scores = 100.0 * np.maximum(vps[:, 0], w * vps[:, 4])
        for j, tau in enumerate(TAU_GRID):
            pred = (scores > tau).astype(np.int64)
            prec = precision_score(y, pred, zero_division=0)
            rec = recall_score(y, pred, zero_division=0)
            f1 = f1_score(y, pred, zero_division=0)
            far = _far(y, pred)
            f1_grid[i, j] = f1
            rows.append({
                "corvid_weight": w,
                "tau": tau,
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1": round(float(f1), 4),
                "FAR": round(float(far), 4),
            })

    csv_path = OUT_DIR / "ablation_tau_corvid.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")

    # --- Heatmap of F1 on the (w, tau) grid -------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    im = ax.imshow(f1_grid, aspect="auto", cmap="viridis", vmin=0.4, vmax=1.0)
    ax.set_xticks(range(len(TAU_GRID)))
    ax.set_xticklabels([str(t) for t in TAU_GRID])
    ax.set_yticks(range(len(W_GRID)))
    ax.set_yticklabels([f"{w:.2f}" for w in W_GRID])
    ax.set_xlabel("DCS alert threshold tau", fontsize=12)
    ax.set_ylabel("Corvid weight w", fontsize=12)
    ax.set_title("Vision-only F1 over (corvid weight, tau) grid", fontsize=12)
    for i in range(len(W_GRID)):
        for j in range(len(TAU_GRID)):
            ax.text(j, i, f"{f1_grid[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if f1_grid[i, j] < 0.7 else "black",
                    fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="F1")
    fig.tight_layout()
    heatmap_path = OUT_DIR / "heatmap_tau_corvid.png"
    fig.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {heatmap_path}")

    # --- Precision-recall curve for the paper choice w = 0.85 -------------
    scores_paper = 100.0 * np.maximum(vps[:, 0], 0.85 * vps[:, 4])
    prec_curve, rec_curve, thr = precision_recall_curve(y, scores_paper)
    f1_curve = 2 * prec_curve * rec_curve / np.maximum(prec_curve + rec_curve, 1e-9)
    best_idx = int(np.argmax(f1_curve[:-1]))
    best_thr = float(thr[best_idx])
    best_f1 = float(f1_curve[best_idx])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rec_curve, prec_curve, color="#3b82f6", lw=2,
            label="Vision-only (w = 0.85)")
    ax.scatter([rec_curve[best_idx]], [prec_curve[best_idx]], color="#10b981",
               zorder=5,
               label=f"max F1 = {best_f1:.3f} at score {best_thr:.1f}")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-recall curve, Vision-only (simulation study)",
                 fontsize=12)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(alpha=0.3)
    pr_path = OUT_DIR / "PR_curve_vision.png"
    fig.savefig(pr_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pr_path}")

    print()
    print("Top 5 (corvid_weight, tau) by F1")
    top = sorted(rows, key=lambda r: r["F1"], reverse=True)[:5]
    for r in top:
        print(f"  w={r['corvid_weight']:.2f}  tau={r['tau']:>2}  "
              f"F1={r['F1']:.4f}  P={r['Precision']:.4f}  "
              f"R={r['Recall']:.4f}  FAR={r['FAR']:.4f}")
    print()
    print(f"Continuous PR-curve max F1 (w = 0.85): {best_f1:.4f} at "
          f"vision_score = {best_thr:.2f}")


if __name__ == "__main__":
    main()
