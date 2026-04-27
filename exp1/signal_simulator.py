"""
Synthetic geophone-style waveforms for 4 paper-facing behaviour classes:
digging, pecking, walking, no_threat.

Soil type scales damping / amplitude / noise (aligned with project soil notes).
"""

from __future__ import annotations

import numpy as np

SOIL = {
    "sandy_loam": {"amp": 1.0, "damp": 0.30, "noise": 0.05},
    "clay": {"amp": 1.4, "damp": 0.60, "noise": 0.03},
    "peat": {"amp": 0.7, "damp": 0.80, "noise": 0.08},
}

SOIL_NAMES = tuple(SOIL.keys())

# Class indices match config.EXP1_CLASS_NAMES
DIG, PECK, WALK, NO_THREAT = 0, 1, 2, 3

# Backward-compatible alias for older code paths and checkpoints.
IDLE = NO_THREAT


def _burst_train(
    t: np.ndarray,
    rng: np.random.Generator,
    amp: float,
    damp: float,
    f_lo: float,
    f_hi: float,
    burst_len: float,
    burst_period: float,
) -> np.ndarray:
    """Sum of short damped sinusoid bursts along time axis t."""
    sig = np.zeros_like(t)
    duration = float(t[-1] - t[0]) if len(t) > 1 else 1.0
    freq = rng.uniform(f_lo, f_hi)
    start = 0.0
    while start < duration - burst_len * 0.5:
        mask = (t >= start) & (t < start + burst_len)
        if np.any(mask):
            phase = rng.uniform(0, 2 * np.pi)
            env = np.exp(-damp * (t[mask] - start))
            sig[mask] += amp * env * np.sin(2 * np.pi * freq * (t[mask] - start) + phase)
        start += burst_period * rng.uniform(0.7, 1.3)
    return sig


def generate_waveform(
    class_idx: int,
    rng: np.random.Generator,
    *,
    sample_rate: int = 1000,
    duration_s: float = 2.0,
    soil: str | None = None,
) -> np.ndarray:
    """Return 1D float32 waveform of length sample_rate * duration_s."""
    soil = soil or SOIL_NAMES[int(rng.integers(0, len(SOIL_NAMES)))]
    p = SOIL[soil]
    n = int(sample_rate * duration_s)
    t = np.linspace(0.0, duration_s, n, dtype=np.float64)
    amp = p["amp"] * (0.7 + 0.6 * rng.random())
    damp = p["damp"] * rng.uniform(0.85, 1.15)
    noise_std = p["noise"] * rng.uniform(0.8, 1.2)

    if class_idx == DIG:
        sig = _burst_train(t, rng, amp, damp, 2.0, 8.0, burst_len=0.35, burst_period=0.45)
    elif class_idx == PECK:
        sig = _burst_train(t, rng, amp * 0.85, damp * 1.1, 6.0, 14.0, burst_len=0.12, burst_period=0.22)
    elif class_idx == WALK:
        # walking: lower-energy, regular footstep-like impacts with more periodic spacing
        sig = _burst_train(t, rng, amp * 0.55, damp * 0.95, 3.0, 6.5, burst_len=0.16, burst_period=0.32)
        sig += 0.18 * amp * np.sin(2 * np.pi * rng.uniform(1.2, 2.4) * t + rng.uniform(0, 2 * np.pi))
    else:
        # no_threat: low-amplitude broadband noise + rare tiny blip
        sig = rng.normal(0.0, noise_std * 1.2, size=n)
        if rng.random() < 0.25:
            t0 = rng.uniform(0.2, duration_s - 0.25)
            m = (t >= t0) & (t < t0 + 0.08)
            sig[m] += 0.15 * amp * np.sin(2 * np.pi * rng.uniform(40, 90) * (t[m] - t0))

    sig += rng.normal(0.0, noise_std, size=n)
    # normalize roughly to [-1, 1] for stable training
    mx = np.max(np.abs(sig)) + 1e-6
    sig = (sig / mx).astype(np.float32)
    return sig


def build_arrays(
    n_per_class: int,
    seed: int,
    *,
    sample_rate: int,
    duration_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return X (N, L) float32, y (N,) int64 with balanced classes."""
    rng = np.random.default_rng(seed)
    n_classes = 4
    n = n_per_class * n_classes
    L = int(sample_rate * duration_s)
    X = np.empty((n, L), dtype=np.float32)
    y = np.empty((n,), dtype=np.int64)
    i = 0
    for c in range(n_classes):
        for _ in range(n_per_class):
            soil = SOIL_NAMES[int(rng.integers(0, len(SOIL_NAMES)))]
            X[i] = generate_waveform(c, rng, sample_rate=sample_rate, duration_s=duration_s, soil=soil)
            y[i] = c
            i += 1
    perm = rng.permutation(n)
    return X[perm], y[perm]
