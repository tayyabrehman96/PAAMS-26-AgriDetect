#!/usr/bin/env python3
"""Create a canonical local `results/exp2` bundle from Colab YOLO runs."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class RunSummary:
    run_name: str
    source_dir: str
    best_epoch: int
    epochs_recorded: int
    model: str | None
    data: str | None
    batch: int | None
    imgsz: int | None
    seed: int | None
    mAP50: float
    mAP50_95: float
    precision: float
    recall: float
    best_weights: str
    last_weights: str | None


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _best_row(results_csv: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    rows = list(csv.DictReader(results_csv.open("r", encoding="utf-8", newline="")))
    if not rows:
        raise SystemExit(f"No rows in {results_csv}")
    best = max(
        rows,
        key=lambda r: (
            float(r["metrics/mAP50(B)"]),
            float(r["metrics/mAP50-95(B)"]),
            float(r["metrics/precision(B)"]),
        ),
    )
    return best, rows


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def summarize_run(run_dir: Path) -> RunSummary:
    args = _load_yaml(run_dir / "args.yaml")
    best_row, rows = _best_row(run_dir / "results.csv")
    best_weights = run_dir / "weights" / "best.pt"
    last_weights = run_dir / "weights" / "last.pt"
    if not best_weights.is_file():
        raise SystemExit(f"Missing {best_weights}")
    return RunSummary(
        run_name=run_dir.name,
        source_dir=str(run_dir.relative_to(ROOT)),
        best_epoch=int(float(best_row["epoch"])),
        epochs_recorded=len(rows),
        model=args.get("model"),
        data=args.get("data"),
        batch=int(args["batch"]) if args.get("batch") is not None else None,
        imgsz=int(args["imgsz"]) if args.get("imgsz") is not None else None,
        seed=int(args["seed"]) if args.get("seed") is not None else None,
        mAP50=float(best_row["metrics/mAP50(B)"]),
        mAP50_95=float(best_row["metrics/mAP50-95(B)"]),
        precision=float(best_row["metrics/precision(B)"]),
        recall=float(best_row["metrics/recall(B)"]),
        best_weights=str(best_weights.relative_to(ROOT)),
        last_weights=str(last_weights.relative_to(ROOT)) if last_weights.is_file() else None,
    )


def write_comparison_table(out_csv: Path, summaries: list[RunSummary]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_name", "mAP50", "mAP50_95", "precision", "recall", "best_epoch", "source_dir"])
        for s in summaries:
            w.writerow(
                [
                    s.run_name,
                    f"{s.mAP50:.4f}",
                    f"{s.mAP50_95:.4f}",
                    f"{s.precision:.4f}",
                    f"{s.recall:.4f}",
                    s.best_epoch,
                    s.source_dir,
                ]
            )


def write_summary_md(
    path: Path,
    chosen: RunSummary,
    summaries: list[RunSummary],
    canonical_best: str,
    canonical_last: str | None,
) -> None:
    lines = [
        "# Exp2 Canonical Artifact Summary",
        "",
        f"Canonical run: `{chosen.run_name}`",
        "",
        "## Selected weights",
        f"- canonical best: `{canonical_best}`",
        f"- canonical last: `{canonical_last or 'n/a'}`",
        f"- source best: `{chosen.best_weights}`",
        f"- source last: `{chosen.last_weights or 'n/a'}`",
        "",
        "## Comparison",
        "",
        "| Run | mAP50 | mAP50-95 | Precision | Recall | Best epoch |",
        "|-----|------:|---------:|----------:|-------:|-----------:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.run_name}` | {s.mAP50:.4f} | {s.mAP50_95:.4f} | {s.precision:.4f} | {s.recall:.4f} | {s.best_epoch} |"
        )
    lines += [
        "",
        "## Notes",
        "- This summary is regenerated from the local `exp2/*/results.csv` files.",
        "- If `exp2/comparison_table.csv` differs, prefer this canonical summary because it is derived from the stored run logs.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_dirs = [
        ROOT / "exp2" / "baseline_yolov5",
        ROOT / "exp2" / "baseline_yolov8s",
    ]
    summaries = [summarize_run(p) for p in run_dirs if p.is_dir()]
    if not summaries:
        raise SystemExit("No exp2 baseline run directories found.")

    chosen = max(summaries, key=lambda s: (s.mAP50, s.mAP50_95, s.precision))
    out_root = ROOT / "results" / "exp2"
    runs_root = out_root / "runs"
    weights_root = out_root / "weights"
    runs_root.mkdir(parents=True, exist_ok=True)
    weights_root.mkdir(parents=True, exist_ok=True)

    for s in summaries:
        src_dir = ROOT / s.source_dir
        dst_dir = runs_root / s.run_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        _copy_if_exists(src_dir / "args.yaml", dst_dir / "args.yaml")
        _copy_if_exists(src_dir / "results.csv", dst_dir / "results.csv")
        _copy_if_exists(src_dir / "weights" / "best.pt", dst_dir / "weights" / "best.pt")
        _copy_if_exists(src_dir / "weights" / "last.pt", dst_dir / "weights" / "last.pt")

    _copy_if_exists(ROOT / chosen.best_weights, weights_root / "best.pt")
    if chosen.last_weights:
        _copy_if_exists(ROOT / chosen.last_weights, weights_root / "last.pt")

    manifest = {
        "canonical_run": chosen.run_name,
        "canonical_best_weights": str((weights_root / "best.pt").relative_to(ROOT)),
        "canonical_last_weights": str((weights_root / "last.pt").relative_to(ROOT))
        if (weights_root / "last.pt").is_file()
        else None,
        "runs": [asdict(s) for s in summaries],
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_comparison_table(out_root / "comparison_table.csv", summaries)
    write_summary_md(
        out_root / "README.md",
        chosen,
        summaries,
        manifest["canonical_best_weights"],
        manifest["canonical_last_weights"],
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
