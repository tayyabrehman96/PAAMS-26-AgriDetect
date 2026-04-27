"""
Reviewer item P3 - feature importance for the Random-Forest coordinator.

Loads results/exp3/coordinator_rf.pkl and plots the impurity-based feature
importances for the 7-feature joint vector phi (see exp3/run_exp3_full.py
build_features and the paper's Section 4.3):

    phi = (geo_dig_p, max(p_vis), p_boar, p_crow, p_pigeon,
           geo_dig_p * p_boar, geo_dig_p * p_crow)

Outputs (under results/exp_revision/):
  - rf_feature_importance.png
  - rf_feature_importance.csv

Run: python tools/feature_importance.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import ROOT  # noqa: E402

OUT_DIR = ROOT / "results" / "exp_revision"
RF_PATH = ROOT / "results" / "exp3" / "coordinator_rf.pkl"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not RF_PATH.is_file():
        raise SystemExit(
            f"\nMissing {RF_PATH}\n"
            "Run: python exp3/run_exp3_full.py first to persist the coordinator RF."
        )
    payload = joblib.load(RF_PATH)
    clf = payload["model"]
    names = list(payload["feature_names"])
    importances = np.asarray(clf.feature_importances_, dtype=np.float64)

    # Per-tree std for an honest error bar.
    per_tree = np.array(
        [t.feature_importances_ for t in clf.estimators_], dtype=np.float64
    )
    stds = per_tree.std(axis=0)

    order = np.argsort(importances)[::-1]
    rows = []
    for rank, j in enumerate(order, start=1):
        rows.append({
            "rank": rank,
            "feature": names[j],
            "importance_mean": round(float(importances[j]), 4),
            "importance_std": round(float(stds[j]), 4),
        })
    csv_path = OUT_DIR / "rf_feature_importance.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")
    for r in rows:
        print(f"  {r['rank']:>2}. {r['feature']:<14}  "
              f"{r['importance_mean']:.4f}  +/- {r['importance_std']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y_pos = np.arange(len(names))[::-1]
    sorted_means = importances[order]
    sorted_stds = stds[order]
    sorted_names = [names[j] for j in order]
    ax.barh(y_pos, sorted_means, xerr=sorted_stds, color="#3b82f6", alpha=0.85,
            error_kw={"lw": 1.2, "ecolor": "#0f172a"})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names, fontsize=11)
    ax.set_xlabel("Mean decrease in impurity (Random Forest)", fontsize=12)
    ax.set_title("Coordinator RF feature importances (simulation study)",
                 fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    png_path = OUT_DIR / "rf_feature_importance.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
