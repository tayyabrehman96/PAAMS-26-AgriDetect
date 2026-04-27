#!/usr/bin/env python3
"""Automated fine-species crop export from a raw YOLO dataset (no manual image renaming).

Example (ds3 has 21 original species in labels):

  python tools/build_fine_crop_dataset.py \\
    --raw data/raw/ds3 \\
    --yaml data/raw/ds3/data.yaml \\
    --out data/fine_crops

Then train:

  python tools/train_fine_classifier.py --data data/fine_crops --epochs 20

To merge **all** raw sources (ds1+ds2+ds3) into one tree with shared slugs (no manual work):

  python tools/build_fine_crops_multi.py --unpack
  python tools/train_fine_classifier.py --data data/fine_crops_all --epochs 25
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fine_species.crop_dataset import build_crop_folders  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Export crops from raw YOLO labels → folder per species.")
    ap.add_argument("--raw", type=Path, required=True, help="Unpacked dataset root (e.g. data/raw/ds3)")
    ap.add_argument("--yaml", type=Path, required=True, help="data.yaml with names list (same nc as label ids)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "fine_crops", help="Output root for ImageFolder layout")
    ap.add_argument("--min-area", type=float, default=0.002, help="Min normalized box area w*h to keep")
    ap.add_argument("--pad", type=float, default=0.08, help="Expand box by this fraction for context")
    args = ap.parse_args()
    raw = args.raw.resolve()
    yml = args.yaml.resolve()
    if not raw.is_dir():
        raise SystemExit(f"Missing raw dir: {raw}")
    if not yml.is_file():
        raise SystemExit(f"Missing yaml: {yml}")
    counts = build_crop_folders(raw, yml, args.out.resolve(), min_area=args.min_area, pad=args.pad)
    print("Wrote crops under", args.out)
    print("Per-split counts:", counts)


if __name__ == "__main__":
    main()
