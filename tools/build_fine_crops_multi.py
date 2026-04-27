#!/usr/bin/env python3
"""
Build one fine-species crop dataset from all unpacked raw sources (ds1, ds2, ds3).

- Reads existing YOLO labels only — no renaming images.
- Maps each dataset's class ids to shared folder slugs in code (see config.DS2_RAW_TO_FINE_SLUG;
  ds3 uses yaml names; ds1 keeps Open-Images names only when they map to the six farm buckets).

  python tools/build_fine_crops_multi.py --unpack
  python tools/train_fine_classifier.py --data data/fine_crops_all --epochs 25

Use ``--out`` to choose output dir; point ANIMAL_INTRUDERS_FINE_CLF at results/fine_classifier/best.pt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_RAW, DS2_RAW_TO_FINE_SLUG, RAW_SUBDIRS  # noqa: E402
from fine_species.multi_crop import build_merged_fine_crops  # noqa: E402
from merge_datasets import ensure_raw_unpacked  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge ds1+ds2+ds3 into unified fine_crops/ (automated).")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "fine_crops_all", help="Output root")
    ap.add_argument("--raw", type=Path, default=DATA_RAW, help="Parent of ds1, ds2, ds3")
    ap.add_argument(
        "--sources",
        type=str,
        default=",".join(RAW_SUBDIRS),
        help="Comma-separated subset of ds1,ds2,ds3",
    )
    ap.add_argument("--unpack", action="store_true", help="Unpack zips via merge_datasets.ensure_raw_unpacked first")
    ap.add_argument("--min-area", type=float, default=0.002)
    ap.add_argument("--pad", type=float, default=0.08)
    ap.add_argument("--no-clear", action="store_true", help="Append into existing out (not recommended)")
    args = ap.parse_args()

    if args.unpack:
        ensure_raw_unpacked()

    sources = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    meta = build_merged_fine_crops(
        args.raw.resolve(),
        sources,
        args.out.resolve(),
        ds2_slug_map=DS2_RAW_TO_FINE_SLUG,
        min_area=args.min_area,
        pad=args.pad,
        clear_out=not args.no_clear,
    )
    print("Wrote merged crops to", args.out)
    print("Splits:", meta.get("split_counts"))
    print("Distinct slugs:", meta.get("n_slugs"))


if __name__ == "__main__":
    main()
