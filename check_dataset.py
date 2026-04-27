"""Stage 1: Class balance + write data/processed/data.yaml for Ultralytics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml

from config import CLASS_NAMES, DATA_PROCESSED, ROOT, SPLIT_FRACTIONS


def _split_stats(split: str) -> tuple[int, int]:
    """Return (image_count, empty_label_count)."""
    img_dir = DATA_PROCESSED / split / "images"
    lbl_dir = DATA_PROCESSED / split / "labels"
    if not img_dir.is_dir():
        return 0, 0
    imgs = list(img_dir.iterdir())
    empty = 0
    for p in imgs:
        stem = p.stem
        lf = lbl_dir / f"{stem}.txt"
        if not lf.is_file() or lf.stat().st_size == 0:
            empty += 1
    return len(imgs), empty


def main() -> None:
    train_lbl = DATA_PROCESSED / "train" / "labels"
    if not train_lbl.is_dir():
        raise SystemExit(f"Missing {train_lbl}. Run merge_datasets.py first.")

    counts: Counter[int] = Counter()
    for lbl in train_lbl.glob("*.txt"):
        try:
            text = lbl.read_text(encoding="utf-8")
        except OSError:
            continue
        if not text.strip():
            continue
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            counts[int(parts[0])] += 1

    print("Annotation counts by unified class (train, non-empty labels only):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:12s}: {counts[i]:7d}")

    yaml_path = DATA_PROCESSED / "data.yaml"
    payload = {
        "path": str(DATA_PROCESSED.as_posix()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"Wrote {yaml_path.relative_to(ROOT)}")

    for split_name, pretty in (("train", "train"), ("valid", "valid"), ("test", "test")):
        n_img, n_empty = _split_stats(split_name)
        pct = n_img / max(n_img, 1) * 100
        print(
            f"Images — {pretty}: {n_img}  (empty labels: {n_empty}, "
            f"{n_empty / max(n_img, 1):.1%})"
        )

    n_train, _ = _split_stats("train")
    n_val, _ = _split_stats("valid")
    n_test, _ = _split_stats("test")
    total = n_train + n_val + n_test
    if total:
        print(
            "Actual split fractions:",
            f"train={n_train/total:.3f} val={n_val/total:.3f} test={n_test/total:.3f}",
            f"(target {SPLIT_FRACTIONS})",
        )


if __name__ == "__main__":
    main()
