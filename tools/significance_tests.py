"""
Reviewer item P2 - statistical significance of the F1 differences.

We use the per-fold predictions saved by exp4/testbed.py
(results/exp4/cv_fold_predictions.npz) to run two complementary tests:

  1. McNemar's test (paired binary predictions). For each pair
     (X vs D) with X in {A, B, C}, we form the 2x2 table of
     (X correct / wrong) x (D correct / wrong) and run the binomial
     mid-p McNemar's test (statsmodels). Small p means the two
     classifiers disagree non-randomly on the same events.

  2. Bootstrap 95% CIs on F1 with B = 1000 resamples per config.

Outputs (under results/exp_revision/):
  - significance.csv     McNemar table per pair
  - bootstrap_ci.csv     F1 mean and 95% CI per config

This is a *simulation study* statistical sanity check.

Run: python tools/significance_tests.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import ROOT  # noqa: E402

OUT_DIR = ROOT / "results" / "exp_revision"
PRED_PATH = ROOT / "results" / "exp4" / "cv_fold_predictions.npz"
N_BOOT = 1000
RNG_SEED = 2024


def _load_preds() -> dict[str, np.ndarray]:
    if not PRED_PATH.is_file():
        raise SystemExit(
            f"\nMissing {PRED_PATH}\n"
            "Run: python exp4/testbed.py first to materialise CV fold predictions."
        )
    data = np.load(PRED_PATH)
    return {k: data[k] for k in data.files}


def _mcnemar(b: int, c: int) -> tuple[float, str]:
    """Binomial / asymptotic McNemar's test.

    b = X correct & D wrong, c = X wrong & D correct.
    Falls back to a hand-coded binomial test if statsmodels is missing.
    """
    try:
        from statsmodels.stats.contingency_tables import mcnemar  # type: ignore

        result = mcnemar([[0, b], [c, 0]], exact=(b + c) < 25, correction=True)
        return float(result.pvalue), "statsmodels"
    except Exception:  # noqa: BLE001
        n = b + c
        if n == 0:
            return 1.0, "fallback (no disagreements)"
        from math import comb

        k = min(b, c)
        p = 0.0
        for i in range(0, k + 1):
            p += comb(n, i) * (0.5 ** n)
        return float(min(1.0, 2 * p)), "fallback"


def _bootstrap_f1(y: np.ndarray, pred: np.ndarray, n_boot: int,
                  rng: np.random.Generator) -> tuple[float, float, float]:
    n = len(y)
    f1s = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1s[i] = f1_score(y[idx], pred[idx], zero_division=0)
    lo, hi = np.percentile(f1s, [2.5, 97.5])
    return float(np.mean(f1s)), float(lo), float(hi)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_preds()
    y = data["y"]
    preds = {cfg: data[cfg] for cfg in ["A", "B", "C", "D"]}
    print(f"Loaded {len(y)} concatenated CV predictions "
          f"(positives = {int(np.sum(y))}, negatives = {int(np.sum(y == 0))})")

    # --- McNemar's tests vs D ---------------------------------------------
    rows_mc: list[dict] = []
    correct = {cfg: (preds[cfg] == y).astype(np.int64) for cfg in preds}
    for cfg in ["A", "B", "C"]:
        x_corr = correct[cfg].astype(bool)
        d_corr = correct["D"].astype(bool)
        b = int(np.sum(x_corr & ~d_corr))   # X right, D wrong
        c = int(np.sum(~x_corr & d_corr))   # X wrong, D right
        a = int(np.sum(x_corr & d_corr))    # both right
        d_cell = int(np.sum(~x_corr & ~d_corr))  # both wrong
        pval, backend = _mcnemar(b, c)
        rows_mc.append({
            "Pair": f"{cfg} vs D",
            "Both_correct": a,
            "X_only_correct": b,
            "D_only_correct": c,
            "Both_wrong": d_cell,
            "p_value": f"{pval:.3e}",
            "significant_alpha_0.05": "yes" if pval < 0.05 else "no",
            "backend": backend,
        })
        print(
            f"  McNemar {cfg} vs D  | both_ok={a}  {cfg}_only={b}  "
            f"D_only={c}  both_wrong={d_cell}  p={pval:.3e}  ({backend})"
        )

    csv_mc = OUT_DIR / "significance.csv"
    with csv_mc.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_mc[0].keys()))
        w.writeheader()
        w.writerows(rows_mc)
    print(f"Wrote {csv_mc}")

    # --- Bootstrap 95% CIs ------------------------------------------------
    rng = np.random.default_rng(RNG_SEED)
    rows_boot: list[dict] = []
    for cfg in ["A", "B", "C", "D"]:
        mean, lo, hi = _bootstrap_f1(y, preds[cfg], N_BOOT, rng)
        f1_point = f1_score(y, preds[cfg], zero_division=0)
        rows_boot.append({
            "Config": cfg,
            "F1_point": round(float(f1_point), 4),
            "F1_bootstrap_mean": round(mean, 4),
            "CI_low_2.5pct": round(lo, 4),
            "CI_high_97.5pct": round(hi, 4),
            "n_bootstrap": N_BOOT,
        })
        print(f"  {cfg}: F1={f1_point:.4f}  bootstrap mean={mean:.4f}  "
              f"95% CI=[{lo:.4f}, {hi:.4f}]")

    csv_boot = OUT_DIR / "bootstrap_ci.csv"
    with csv_boot.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_boot[0].keys()))
        w.writeheader()
        w.writerows(rows_boot)
    print(f"Wrote {csv_boot}")


if __name__ == "__main__":
    main()
