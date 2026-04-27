"""
Experiment 3: simulate farm events, geophone (Exp1 behavior CNN), vision scores,
and binary DCS fusion configs A-D.

Writes results/exp3/ablation_table.csv and roc_curves.png.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_curve,
)

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import (  # noqa: E402
    CLASS_NAMES,
    DCS_ALERT_THRESHOLD,
    EXP1,
    EXP1_CLASS_NAMES,
    EXP1_TO_PAPER_BEHAVIOR,
    FUSION_CONFIGS,
    ROOT,
)
from exp1.cnn1d import load_exp1_cnn  # noqa: E402
from exp1.signal_simulator import DIG, NO_THREAT, PECK, WALK, generate_waveform  # noqa: E402

RESULTS_DIR = ROOT / "results" / "exp3"
GEO_WEIGHTS = ROOT / "results" / "exp1" / "best_model.pt"
N_EVENTS = 2000
RNG_SEED = 42


@dataclass
class Event:
    threat: bool
    signal_class: int  # behavior index for waveform generator
    waveform: np.ndarray


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-9)


def simulate_events(
    n: int,
    rng: np.random.Generator,
    *,
    sample_rate: int,
    duration_s: float,
) -> list[Event]:
    events: list[Event] = []
    for _ in range(n):
        threat = rng.random() < 0.42
        if threat:
            if rng.random() < 0.76:
                sig = DIG
            else:
                sig = PECK
        else:
            r = rng.random()
            if r < 0.5:
                sig = NO_THREAT
            elif r < 0.85:
                sig = WALK
            elif r < 0.95:
                sig = PECK
            else:
                sig = DIG  # occasional benign dig-like noise
        wf = generate_waveform(sig, rng, sample_rate=sample_rate, duration_s=duration_s)
        events.append(Event(threat=threat, signal_class=sig, waveform=wf))
    return events


def vision_probs(event: Event, rng: np.random.Generator) -> np.ndarray:
    """Noisy 6-class species distribution (order matches config.CLASS_NAMES)."""
    logits = rng.normal(0.0, 0.35, size=len(CLASS_NAMES))
    if event.threat:
        logits[0] += rng.uniform(1.8, 3.2)  # wild_boar
        logits[4] += rng.uniform(0.4, 1.2)  # crow
    else:
        logits[5] += rng.uniform(1.2, 2.4)  # pigeon
        logits[1] += rng.uniform(0.2, 0.9)  # deer
    if rng.random() < 0.12:
        logits += rng.normal(0, 0.6, size=logits.shape)
    return _softmax(logits)


def _paper_behavior_name(label: str) -> str:
    return str(EXP1_TO_PAPER_BEHAVIOR.get(label, label))


def geo_threat_prob(
    model: torch.nn.Module,
    wf: np.ndarray,
    device: torch.device,
    classes: list[str],
) -> float:
    x = torch.from_numpy(wf).float().view(1, 1, -1).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    if not classes:
        classes = list(EXP1_CLASS_NAMES[: len(probs)])
    threat_p = 0.0
    for i, cls_name in enumerate(classes[: len(probs)]):
        if _paper_behavior_name(str(cls_name)) in {"digging", "pecking"}:
            threat_p += float(probs[i])
    return float(threat_p)


def vision_score(vp: np.ndarray) -> float:
    """High when boar/crow dominate (threat proxy)."""
    boar, crow = vp[0], vp[4]
    return float(100.0 * max(boar, crow * 0.85))


def build_features(geo_p: float, vp: np.ndarray) -> np.ndarray:
    return np.array(
        [
            geo_p,
            float(np.max(vp)),
            float(vp[0]),
            float(vp[4]),
            float(vp[5]),
            float(geo_p * vp[0]),
            float(geo_p * vp[4]),
        ],
        dtype=np.float32,
    )


def false_alert_rate(y_true: np.ndarray, y_pred_alert: np.ndarray) -> float:
    """Among non-threats, fraction flagged as alert."""
    mask = y_true == 0
    if not np.any(mask):
        return 0.0
    fp = np.sum((y_pred_alert[mask] == 1))
    return fp / float(np.sum(mask))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    sr = int(EXP1["sample_rate"])
    dur = float(EXP1["duration_s"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not GEO_WEIGHTS.is_file():
        raise SystemExit(f"Missing {GEO_WEIGHTS}. Run exp1/train_exp1.py first.")
    geo_model, geo_classes = load_exp1_cnn(GEO_WEIGHTS, device=device)

    events = simulate_events(N_EVENTS, rng, sample_rate=sr, duration_s=dur)
    y = np.array([int(e.threat) for e in events], dtype=np.int64)
    dig_probs = np.array([geo_threat_prob(geo_model, e.waveform, device, geo_classes) for e in events])
    vision_ps = np.array([vision_probs(e, rng) for e in events])
    v_scores = np.array([vision_score(vp) for vp in vision_ps])
    geo_scores = dig_probs * 100.0

    X = np.stack([build_features(dig_probs[i], vision_ps[i]) for i in range(N_EVENTS)])

    # --- Config A vision-only, B geo-only, C weighted fusion ---
    alert_a = (v_scores > DCS_ALERT_THRESHOLD).astype(np.int64)
    alert_b = (geo_scores > DCS_ALERT_THRESHOLD).astype(np.int64)
    combo = 0.5 * v_scores + 0.5 * geo_scores
    alert_c = (combo > DCS_ALERT_THRESHOLD).astype(np.int64)

    # --- Config D: RandomForest on train slice ---
    n_train = int(0.55 * N_EVENTS)
    idx = np.arange(N_EVENTS)
    rng.shuffle(idx)
    tr, te = idx[:n_train], idx[n_train:]
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=RNG_SEED,
        class_weight="balanced_subsample",
    )
    clf.fit(X[tr], y[tr])
    proba_d = clf.predict_proba(X)[:, 1]
    alert_d = (proba_d >= 0.52).astype(np.int64)

    # Persist the coordinator RF so the live simulator and downstream
    # tools (feature importance, latency bench) can reuse the exact
    # estimator instead of a hand-tuned heuristic.
    rf_payload = {
        "model": clf,
        "feature_names": [
            "geo_dig_p",
            "vision_max",
            "p_boar",
            "p_crow",
            "p_pigeon",
            "geo_x_boar",
            "geo_x_crow",
        ],
        "alert_threshold_proba": 0.52,
        "training_n_events": int(N_EVENTS),
        "training_n_train": int(n_train),
        "rng_seed": RNG_SEED,
        "note": "Trained on simulator-internal events; AgriDetect simulation study (no field data).",
    }
    rf_path = RESULTS_DIR / "coordinator_rf.pkl"
    joblib.dump(rf_payload, rf_path)
    print("Wrote", rf_path)

    rows = []

    for cfg, pred, score_cont in [
        (FUSION_CONFIGS["A"]["label"], alert_a, v_scores / 100.0),
        (FUSION_CONFIGS["B"]["label"], alert_b, dig_probs),
        (FUSION_CONFIGS["C"]["label"], alert_c, combo / 100.0),
        (FUSION_CONFIGS["D"]["label"], alert_d, proba_d),
    ]:
        acc = accuracy_score(y, pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0
        )
        far = false_alert_rate(y, pred)
        rows.append(
            {
                "Config": cfg,
                "Accuracy": round(float(acc), 4),
                "F1": round(float(f1), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "False Alert Rate": round(float(far), 4),
            }
        )

    csv_path = RESULTS_DIR / "ablation_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Wrote", csv_path)
    for r in rows:
        print(r)

    # ROC plot (four curves)
    fig, ax = plt.subplots(figsize=(7, 6))
    for cfg, pred, score_cont in [
        (FUSION_CONFIGS["A"]["label"], alert_a, v_scores / 100.0),
        (FUSION_CONFIGS["B"]["label"], alert_b, dig_probs),
        (FUSION_CONFIGS["C"]["label"], alert_c, combo / 100.0),
        (FUSION_CONFIGS["D"]["label"], alert_d, proba_d),
    ]:
        fpr, tpr, _ = roc_curve(y, score_cont)
        ax.plot(fpr, tpr, lw=2, label=f"{cfg} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC — threat detection (simulated events)")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    roc_path = RESULTS_DIR / "roc_curves.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    print("Wrote", roc_path)

    # Confusion for config D on full set (sanity)
    cm = confusion_matrix(y, alert_d, labels=[0, 1])
    print("Config D confusion (rows true non-threat/threat):", cm)


if __name__ == "__main__":
    main()
