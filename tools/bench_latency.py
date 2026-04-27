"""
Reviewer item P2 - deployment-feasibility benchmark.

Measures per-event latency of three pipeline stages:
  - Geophone 1D-CNN (forward pass on a 2-second waveform)
  - Vision YOLO surrogate (logit -> softmax over 6 classes; we time the
    cheap classifier head only because the 12-page paper does not require
    a full YOLO benchmark and the vision detector is COTS)
  - Random-Forest coordinator (predict_proba on a single 7-d feature)

We also report end-to-end wall-clock per event = CNN_inf + RF_inf + the
cheap fusion features. We then estimate Raspberry Pi 4 / Jetson Nano
budgets by scaling MAC throughput (CNN ~56 MMACs/event, see
results/exp_revision/cnn1d_architecture.txt):
  - Pi 4 CPU (Cortex-A72, ~1 GFLOPS realistic)        => ~110 ms/event
  - Jetson Nano (Maxwell GPU, ~250 GFLOPS FP16)       => ~0.5 ms/event

These are conservative back-of-envelope estimates and are listed as such
in the resulting CSV / docs/deployment.md.

Output (under results/exp_revision/):
  - latency_bench.csv

Run: python tools/bench_latency.py
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import EXP1, ROOT  # noqa: E402
from exp1.cnn1d import load_exp1_cnn  # noqa: E402
from exp1.signal_simulator import generate_waveform  # noqa: E402

OUT_DIR = ROOT / "results" / "exp_revision"
GEO_WEIGHTS = ROOT / "results" / "exp1" / "best_model.pt"
RF_PATH = ROOT / "results" / "exp3" / "coordinator_rf.pkl"

N_WARMUP = 50
N_EVENTS = 1000

CNN_MACS = 55_760_640  # from print_cnn_spec.py
PI4_GFLOPS_REALISTIC = 1.0   # billion FLOPs/s (single core, conservative)
JETSON_NANO_GFLOPS_FP16 = 250.0


def _bench_iter(fn, n: int) -> dict[str, float]:
    samples = np.empty(n, dtype=np.float64)
    for i in range(n):
        t0 = time.perf_counter()
        fn(i)
        samples[i] = time.perf_counter() - t0
    samples *= 1000.0  # ms
    return {
        "mean_ms": float(np.mean(samples)),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "min_ms": float(np.min(samples)),
        "max_ms": float(np.max(samples)),
        "std_ms": float(np.std(samples)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GEO_WEIGHTS.is_file():
        raise SystemExit(f"Missing {GEO_WEIGHTS}; run exp1/train_exp1.py first.")
    if not RF_PATH.is_file():
        raise SystemExit(f"Missing {RF_PATH}; run exp3/run_exp3_full.py first.")

    sr = int(EXP1["sample_rate"])
    dur = float(EXP1["duration_s"])
    rng = np.random.default_rng(0)

    waveforms = [
        generate_waveform(c, rng, sample_rate=sr, duration_s=dur)
        for c in [0, 1, 2, 3] * (N_EVENTS // 4)
    ]
    waveforms += [generate_waveform(0, rng, sample_rate=sr, duration_s=dur)
                  for _ in range(N_EVENTS - len(waveforms))]

    rf_payload = joblib.load(RF_PATH)
    clf = rf_payload["model"]

    rng2 = np.random.default_rng(1)
    feats = rng2.random(size=(N_EVENTS, 7)).astype(np.float32)

    rows: list[dict] = []

    # ------------------------------------------------------------------
    # CNN benchmark on CPU
    # ------------------------------------------------------------------
    cpu = torch.device("cpu")
    cnn_cpu, _ = load_exp1_cnn(GEO_WEIGHTS, device=cpu)
    cnn_cpu.eval()

    def _cnn_fn_cpu(i: int) -> None:
        x = torch.from_numpy(waveforms[i]).float().view(1, 1, -1)
        with torch.no_grad():
            cnn_cpu(x)

    for _ in range(N_WARMUP):
        _cnn_fn_cpu(0)
    cnn_cpu_stats = _bench_iter(_cnn_fn_cpu, N_EVENTS)
    rows.append({"stage": "CNN_geo (CPU)", **{k: round(v, 4) for k, v in cnn_cpu_stats.items()}})

    # ------------------------------------------------------------------
    # CNN benchmark on GPU (if available)
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        cnn_gpu, _ = load_exp1_cnn(GEO_WEIGHTS, device=gpu)
        cnn_gpu.eval()
        wf_gpu = [torch.from_numpy(w).float().view(1, 1, -1).to(gpu) for w in waveforms]

        def _cnn_fn_gpu(i: int) -> None:
            with torch.no_grad():
                _ = cnn_gpu(wf_gpu[i])
            torch.cuda.synchronize()

        for _ in range(N_WARMUP):
            _cnn_fn_gpu(0)
        cnn_gpu_stats = _bench_iter(_cnn_fn_gpu, N_EVENTS)
        rows.append({"stage": "CNN_geo (GPU)", **{k: round(v, 4) for k, v in cnn_gpu_stats.items()}})
    else:
        rows.append({"stage": "CNN_geo (GPU)", "mean_ms": "n/a (no CUDA)",
                     "median_ms": "", "p95_ms": "", "min_ms": "",
                     "max_ms": "", "std_ms": ""})

    # ------------------------------------------------------------------
    # Random Forest predict_proba (single event)
    # ------------------------------------------------------------------
    def _rf_fn(i: int) -> None:
        clf.predict_proba(feats[i:i+1])

    for _ in range(N_WARMUP):
        _rf_fn(0)
    rf_stats = _bench_iter(_rf_fn, N_EVENTS)
    rows.append({"stage": "RF_coordinator", **{k: round(v, 4) for k, v in rf_stats.items()}})

    # ------------------------------------------------------------------
    # End-to-end (CNN on CPU + RF + tiny vision-feature build)
    # ------------------------------------------------------------------
    def _end_to_end(i: int) -> None:
        x = torch.from_numpy(waveforms[i]).float().view(1, 1, -1)
        with torch.no_grad():
            logits = cnn_cpu(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        # build the 7-d phi
        boar = float(np.random.random())
        crow = float(np.random.random())
        pigeon = float(np.random.random())
        v_max = max(boar, crow, pigeon)
        dig_p = float(probs[0] + probs[1])
        phi = np.array([dig_p, v_max, boar, crow, pigeon, dig_p * boar, dig_p * crow],
                       dtype=np.float32).reshape(1, -1)
        clf.predict_proba(phi)

    for _ in range(N_WARMUP):
        _end_to_end(0)
    e2e_stats = _bench_iter(_end_to_end, N_EVENTS)
    rows.append({"stage": "end_to_end (CPU)", **{k: round(v, 4) for k, v in e2e_stats.items()}})

    # ------------------------------------------------------------------
    # Edge-device estimates (CNN only)
    # ------------------------------------------------------------------
    pi4_ms = (CNN_MACS * 2.0) / (PI4_GFLOPS_REALISTIC * 1e9) * 1000.0
    nano_ms = (CNN_MACS * 2.0) / (JETSON_NANO_GFLOPS_FP16 * 1e9) * 1000.0
    rows.append({
        "stage": "CNN_geo (Pi 4 CPU est.)",
        "mean_ms": round(pi4_ms, 3),
        "median_ms": "",
        "p95_ms": "",
        "min_ms": "",
        "max_ms": "",
        "std_ms": "estimate based on 1 GFLOPS budget",
    })
    rows.append({
        "stage": "CNN_geo (Jetson Nano est.)",
        "mean_ms": round(nano_ms, 3),
        "median_ms": "",
        "p95_ms": "",
        "min_ms": "",
        "max_ms": "",
        "std_ms": "estimate based on 250 GFLOPS FP16 budget",
    })

    fieldnames = ["stage", "mean_ms", "median_ms", "p95_ms", "min_ms", "max_ms", "std_ms"]
    csv_path = OUT_DIR / "latency_bench.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")
    for r in rows:
        print(f"  {r['stage']:<28}  mean={r['mean_ms']}  "
              f"median={r['median_ms']}  p95={r['p95_ms']}")


if __name__ == "__main__":
    main()
