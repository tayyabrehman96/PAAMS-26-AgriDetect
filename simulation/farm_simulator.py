"""
Farm perimeter MAS-style simulation (Geophone, Vision, Coordinator agents).

Uses a small explicit multi-agent loop (same roles as a Mesa model). Mesa 3.x
changed scheduling APIs; this file stays dependency-light while matching the
PAAMS narrative (three agents + DCS fusion modes A–D).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from config import (  # noqa: E402
    CLASS_NAMES,
    DCS_ALERT_THRESHOLD,
    DCS_SEMANTICS_NOTE,
    FUSION_CONFIGS,
    ROOT,
)

FusionMode = Literal["A", "B", "C", "D"]

# Persisted Random-Forest coordinator (trained in exp3/run_exp3_full.py).
# When this file exists we replace the legacy hand-tuned proxy with the
# real RF so the live simulator and the offline testbed agree on mode D.
COORDINATOR_RF_PATH = ROOT / "results" / "exp3" / "coordinator_rf.pkl"


@dataclass
class AgentReading:
    geo_dig: float
    vision_max: float
    vision_boar: float
    vision_crow: float
    dcs: float
    fusion: FusionMode
    species_argmax: str
    alert: bool


class GeophoneAgent:
    """Emits dig probability (0-1) from a synthetic geophone-style proxy."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def sense(self, threat: bool) -> float:
        base = self.rng.uniform(0.15, 0.45)
        if threat:
            base += self.rng.uniform(0.35, 0.55)
        else:
            base += self.rng.uniform(-0.05, 0.12)
        return float(max(0.0, min(1.0, base)))


class VisionAgent:
    """Emits coarse vision confidences (0-1 scale for charting)."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def sense(self, threat: bool) -> tuple[float, float, float, float, str]:
        """Returns (max_prob, boar_prob, crow_prob, pigeon_prob, argmax_label)."""
        logits = [self.rng.gauss(0.0, 0.35) for _ in CLASS_NAMES]
        if threat:
            logits[0] += self.rng.uniform(1.2, 2.4)
            logits[4] += self.rng.uniform(0.4, 1.1)
        else:
            logits[5] += self.rng.uniform(0.8, 1.8)
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        s = sum(exps) + 1e-9
        probs = [e / s for e in exps]
        k = int(max(range(len(probs)), key=lambda i: probs[i]))
        return (
            float(max(probs)),
            float(probs[0]),
            float(probs[4]),
            float(probs[5]),
            CLASS_NAMES[k],
        )


class CoordinatorAgent:
    """Fuses modalities into DCS (0-100) and alert vs threshold.

    Mode D ("learned coordinator") uses the persisted Random-Forest from
    `exp3/run_exp3_full.py` when available, so the live simulator and the
    offline testbed score events with the same estimator. If the pickle
    is missing (e.g. before exp3 has been run) we fall back to the
    legacy nonlinear proxy so the dashboard still works.
    """

    def __init__(self) -> None:
        self._rf = None
        self._rf_threshold_proba = 0.52
        try:
            if COORDINATOR_RF_PATH.is_file():
                import joblib  # local import: keep module dependency-light

                payload = joblib.load(COORDINATOR_RF_PATH)
                self._rf = payload.get("model")
                self._rf_threshold_proba = float(
                    payload.get("alert_threshold_proba", 0.52)
                )
        except Exception:  # noqa: BLE001
            self._rf = None  # silent fallback to heuristic

    def _phi(
        self, dig_p: float, vmax: float, v_boar: float, v_crow: float, v_pigeon: float
    ) -> list[float]:
        return [
            float(dig_p),
            float(vmax),
            float(v_boar),
            float(v_crow),
            float(v_pigeon),
            float(dig_p * v_boar),
            float(dig_p * v_crow),
        ]

    def fuse(
        self,
        fusion: FusionMode,
        dig_p: float,
        vmax: float,
        v_boar: float,
        v_crow: float,
        threshold: float,
        v_pigeon: float = 0.0,
    ) -> tuple[float, bool]:
        geo = dig_p * 100.0
        vis = max(v_boar, v_crow * 0.85) * 100.0
        if fusion == "A":
            dcs = vis
        elif fusion == "B":
            dcs = geo
        elif fusion == "C":
            dcs = 0.5 * vis + 0.5 * geo
        else:
            if self._rf is not None:
                phi = [self._phi(dig_p, vmax, v_boar, v_crow, v_pigeon)]
                proba = float(self._rf.predict_proba(phi)[0, 1])
                dcs = 100.0 * proba
            else:
                # Legacy nonlinear proxy used only when the trained RF
                # has not yet been materialised on disk.
                dcs = float(
                    42.0
                    + 38.0 * dig_p
                    + 22.0 * max(v_boar, v_crow)
                    + 8.0 * math.sin(dig_p * math.pi)
                )
                dcs = max(0.0, min(100.0, dcs))
        return dcs, bool(dcs > threshold)


class FarmModel:
    """Steps the three agents once per farm event."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.geo = GeophoneAgent(self.rng)
        self.vis = VisionAgent(self.rng)
        self.coord = CoordinatorAgent()

    def step(self, fusion: FusionMode, threshold: float) -> tuple[bool, AgentReading]:
        threat = self.rng.random() < 0.38
        dig_p = self.geo.sense(threat)
        vmax, v_boar, v_crow, v_pigeon, sp = self.vis.sense(threat)
        dcs, alert = self.coord.fuse(
            fusion, dig_p, vmax, v_boar, v_crow, threshold, v_pigeon=v_pigeon
        )
        reading = AgentReading(
            geo_dig=dig_p,
            vision_max=vmax,
            vision_boar=v_boar,
            vision_crow=v_crow,
            dcs=dcs,
            fusion=fusion,
            species_argmax=sp,
            alert=alert,
        )
        return threat, reading


def run_batch(
    steps: int,
    *,
    fusion: FusionMode,
    threshold: float,
    seed: int,
) -> list[dict]:
    model = FarmModel(seed=seed)
    out: list[dict] = []
    for t in range(steps):
        threat, r = model.step(fusion, threshold)
        row = {
            "t": t,
            "threat": threat,
            "fusion_label": str(FUSION_CONFIGS[fusion]["label"]),
            "dcs_note": DCS_SEMANTICS_NOTE,
            **asdict(r),
        }
        out.append(row)
    return out


def run_stream_jsonl(
    out_path: Path,
    *,
    fusion: FusionMode,
    threshold: float,
    seed: int,
    interval_s: float,
) -> None:
    """Append one JSON object per line forever (Ctrl+C to stop). Dashboard polls last line."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = FarmModel(seed=seed)
    seq = 0
    print(
        f"Streaming to {out_path} every {interval_s}s "
        f"(fusion={fusion} {FUSION_CONFIGS[fusion]['label']} threshold={threshold}). Ctrl+C to stop.",
        flush=True,
    )
    try:
        while True:
            threat, r = model.step(fusion, threshold)
            row = {
                "seq": seq,
                "threat": threat,
                "fusion_label": str(FUSION_CONFIGS[fusion]["label"]),
                "dcs_note": DCS_SEMANTICS_NOTE,
                **asdict(r),
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            seq += 1
            time.sleep(max(0.05, interval_s))
    except KeyboardInterrupt:
        print(f"\nStopped after {seq} events.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Farm MAS simulator (stdout / JSON file).")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--fusion", choices=["A", "B", "C", "D"], default="D")
    p.add_argument("--threshold", type=float, default=DCS_ALERT_THRESHOLD)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--write-json",
        type=str,
        default="",
        help="Optional path relative to repo root, e.g. results/latest_events.json",
    )
    p.add_argument(
        "--stream-jsonl",
        type=str,
        default="",
        metavar="REL_PATH",
        help="Append one event per line to this path (repo-relative), e.g. results/live_sim.jsonl. Runs until Ctrl+C.",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between events when --stream-jsonl is set (default 1.0).",
    )
    args = p.parse_args()

    if args.stream_jsonl:
        out = _REPO / args.stream_jsonl
        run_stream_jsonl(
            out,
            fusion=args.fusion,
            threshold=args.threshold,
            seed=args.seed,
            interval_s=args.interval,
        )
        return

    events = run_batch(args.steps, fusion=args.fusion, threshold=args.threshold, seed=args.seed)
    print(json.dumps(events[:3], indent=2))
    print(f"... ({len(events)} events) fusion={args.fusion} threshold={args.threshold}")

    if args.write_json:
        path = _REPO / args.write_json
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(events, indent=2), encoding="utf-8")
        print("Wrote", path)


if __name__ == "__main__":
    main()
