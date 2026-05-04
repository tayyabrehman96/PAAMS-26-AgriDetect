"""
Reproduce Table 4 (per-source image audit) and Table 5 (split instance counts)
for samplepaper.tex. Requires data/raw (after unpack) and data/processed (after
merge_datasets.py) on disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import CLASS_NAMES, DATA_PROCESSED, DATA_RAW
from merge_datasets import (
    DS2_CLASS_TO_UNIFIED,
    DS3_CLASS_TO_UNIFIED,
    _find_label_for_image,
    _image_dir,
    _parse_yolo_line,
    load_ds1_class_map,
)

AuditLabel = Literal["unchanged", "relabelled", "discarded"]


def _as_class_map(m: dict[int, int]) -> dict[int, int | None]:
    return {int(k): int(v) for k, v in m.items()}


def _audit_label_file(
    label_path: Path | None,
    class_map: dict[int, int | None],
) -> AuditLabel:
    if label_path is None or not label_path.is_file():
        return "discarded"
    try:
        text = label_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "discarded"

    kept_pairs: list[tuple[int, int]] = []
    any_dropped_annotation = False

    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            raw_cls = int(float(parts[0]))
        except ValueError:
            any_dropped_annotation = True
            continue

        in_map = raw_cls in class_map and class_map[raw_cls] is not None
        parsed = _parse_yolo_line(
            parts,
            class_map,
        )
        if not parsed:
            any_dropped_annotation = True
            continue
        for new_cls, _, _, _, _ in parsed:
            kept_pairs.append((raw_cls, int(new_cls)))

    if not kept_pairs:
        return "discarded"

    identity = all(r == n for r, n in kept_pairs)
    if identity and not any_dropped_annotation:
        return "unchanged"
    return "relabelled"


def _iter_raw_images_and_labels(
    ds_name: str,
    class_map: dict[int, int | None],
) -> list[tuple[Path, Path | None]]:
    raw_dir = DATA_RAW / ds_name
    out: list[tuple[Path, Path | None]] = []
    for split in ("train", "valid", "test"):
        img_root = _image_dir(raw_dir, split)
        if img_root is None:
            continue
        exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
        images: list[Path] = []
        for pat in exts:
            images.extend(img_root.glob(pat))
        for img_path in sorted(set(images)):
            lbl = _find_label_for_image(img_path, split, raw_dir)
            out.append((img_path, lbl))
    return out


def _audit_many_parallel(
    items: list[tuple[Path, Path | None]],
    class_map: dict[int, int | None],
) -> Counter[str]:
    labels = [lbl for _img, lbl in items]
    workers = min(32, max(4, (os.cpu_count() or 4) * 4))

    def one(lbl: Path | None) -> AuditLabel:
        return _audit_label_file(lbl, class_map)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, labels))
    return Counter(results)


def compute_audit_by_source() -> dict[str, dict[str, int]]:
    ds1_yaml = DATA_RAW / "ds1" / "data.yaml"
    if not ds1_yaml.is_file():
        raise FileNotFoundError(f"Missing {ds1_yaml}; unpack Stage-1 zips first.")

    ds1_map = load_ds1_class_map(ds1_yaml)
    maps: tuple[tuple[str, dict[int, int | None]], ...] = (
        ("ds1", ds1_map),
        ("ds2", _as_class_map(DS2_CLASS_TO_UNIFIED)),
        ("ds3", _as_class_map(DS3_CLASS_TO_UNIFIED)),
    )

    result: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = Counter()

    for ds_name, cmap in maps:
        items = _iter_raw_images_and_labels(ds_name, cmap)
        n_img = len(items)
        label_counts = _audit_many_parallel(items, cmap)
        result[ds_name] = {
            "original": n_img,
            "unchanged": label_counts["unchanged"],
            "relabelled": label_counts["relabelled"],
            "discarded": label_counts["discarded"],
        }
        for k in ("original", "unchanged", "relabelled", "discarded"):
            totals[k] += result[ds_name][k]

    result["_totals"] = dict(totals)
    return result


def _count_instances_split(split_folder: str) -> Counter[int]:
    """split_folder is 'train', 'valid', or 'test'."""
    lbl_dir = DATA_PROCESSED / split_folder / "labels"
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Missing {lbl_dir}; run merge_datasets.py first.")
    c: Counter[int] = Counter()
    for lbl in lbl_dir.glob("*.txt"):
        try:
            text = lbl.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                cls = int(parts[0])
            except ValueError:
                continue
            c[cls] += 1
    return c


def compute_split_instance_table() -> dict[str, dict[str, int]]:
    train = _count_instances_split("train")
    valid = _count_instances_split("valid")
    test = _count_instances_split("test")

    rows: dict[str, dict[str, int]] = {}
    col_train = col_val = col_test = 0
    for i, name in enumerate(CLASS_NAMES):
        t, v, te = train[i], valid[i], test[i]
        rows[name] = {"train": t, "valid": v, "test": te, "total": t + v + te}
        col_train += t
        col_val += v
        col_test += te

    rows["_totals"] = {
        "train": col_train,
        "valid": col_val,
        "test": col_test,
        "total": col_train + col_val + col_test,
    }
    return rows


def _latex_num(n: int) -> str:
    s = f"{n:,}".replace(",", r"\,")
    return s


def main() -> None:
    p = argparse.ArgumentParser(description="Paper Table 4/5 dataset statistics.")
    p.add_argument("--json", action="store_true", help="Print JSON only.")
    args = p.parse_args()

    if not args.json:
        print("Computing audit (raw scan)...", flush=True)
    audit = compute_audit_by_source()
    if not args.json:
        print("Computing split instance counts...", flush=True)
    splits = compute_split_instance_table()

    if args.json:
        print(json.dumps({"audit": audit, "split_instances": splits}, indent=2))
        return

    print("=== Table 4 audit (images per source) ===")
    for key in ("ds1", "ds2", "ds3"):
        r = audit[key]
        print(
            f"{key}: original={r['original']} unchanged={r['unchanged']} "
            f"relabelled={r['relabelled']} discarded={r['discarded']}"
        )
    t = audit["_totals"]
    print(f"TOTAL: original={t['original']} unchanged={t['unchanged']} ...")

    print("\nLaTeX tab:audit body (numbers use thin space):")
    for key, row_label in (
        ("ds1", r"DS1 (animal-v1-animals)"),
        ("ds2", r"DS2 (telkom-animals-v3i)"),
        ("ds3", r"DS3 (project-one-wildlife-\ldots)"),
    ):
        r = audit[key]
        print(
            f"{row_label} & {_latex_num(r['original'])} & {_latex_num(r['unchanged'])} & "
            f"{_latex_num(r['relabelled'])} & {_latex_num(r['discarded'])} \\\\"
        )
    r = audit["_totals"]
    print(
        r"\textbf{Total} & \textbf{" + _latex_num(r["original"]) + r"} & \textbf{"
        + _latex_num(r["unchanged"])
        + r"} & \textbf{"
        + _latex_num(r["relabelled"])
        + r"} & \textbf{"
        + _latex_num(r["discarded"])
        + r"} \\"
    )

    print("\n=== Table 5 instances (bounding boxes per split) ===")
    class_paper_names = [
        "boar",
        "deer",
        "rabbit",
        "rodent",
        "crow",
        "pigeon",
    ]
    for pap, cfg in zip(class_paper_names, CLASS_NAMES):
        r = splits[cfg]
        print(f"{pap} ({cfg}): train={r['train']} val={r['valid']} test={r['test']}")

    print("\nLaTeX tab:split-counts body:")
    for pap, cfg in zip(class_paper_names, CLASS_NAMES):
        r = splits[cfg]
        print(
            f"{pap} & {_latex_num(r['train'])} & {_latex_num(r['valid'])} & "
            f"{_latex_num(r['test'])} & {_latex_num(r['total'])} \\\\"
        )
    r = splits["_totals"]
    print(
        r"\textbf{Total} & \textbf{"
        + _latex_num(r["train"])
        + r"} & \textbf{"
        + _latex_num(r["valid"])
        + r"} & \textbf{"
        + _latex_num(r["test"])
        + r"} & \textbf{"
        + _latex_num(r["total"])
        + r"} \\"
    )


if __name__ == "__main__":
    main()
