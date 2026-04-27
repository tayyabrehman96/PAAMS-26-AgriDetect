"""Merge fine-species crops from ds1 + ds2 + ds3 into one ImageFolder tree (no manual renaming)."""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path
from typing import Callable

import yaml
from PIL import Image

from fine_species.crop_dataset import (
    _image_dir,
    _label_dir,
    load_class_id_to_name,
    slug_class_name,
)
from fine_species.yolo_parse import read_label_instances, xyxy_pixel


def _slug_for_ds3(cls: int, id_to_name: dict[int, str]) -> str | None:
    name = id_to_name.get(cls)
    return slug_class_name(name) if name else None


def _slug_for_ds2(cls: int, ds2_map: dict[int, str]) -> str | None:
    return ds2_map.get(cls)


def _slug_for_ds1(cls: int, id_to_name: dict[int, str], infer_keep: Callable[[str], int | None]) -> str | None:
    name = id_to_name.get(cls)
    if not name:
        return None
    if infer_keep(name) is None:
        return None
    return slug_class_name(name)


def build_merged_fine_crops(
    raw_root: Path,
    sources: tuple[str, ...],
    out_root: Path,
    *,
    ds2_slug_map: dict[int, str],
    min_area: float = 0.002,
    pad: float = 0.08,
    splits: tuple[str, ...] = ("train", "valid", "test"),
    jpeg_quality: int = 92,
    clear_out: bool = True,
) -> dict[str, object]:
    """
    Walk ``raw_root/{ds1,ds2,ds3}``, map each source's class ids to canonical slugs in code,
    write ``out_root/{split}/{slug}/{ds_key}_{stem}_{i}.jpg``.

    Returns metadata dict with per-split counts and slug histogram.
    """
    from merge_datasets import infer_ds1_unified_id

    raw_root = Path(raw_root)
    out_root = Path(out_root)
    if clear_out and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    split_counts: Counter[str] = Counter()
    slug_counts: Counter[str] = Counter()
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.JPG", "*.PNG")

    for ds_key in sources:
        sub = raw_root / ds_key
        yml = sub / "data.yaml"
        if not sub.is_dir() or not yml.is_file():
            continue

        id_to_name = load_class_id_to_name(yml)

        def map_cls(cls: int) -> str | None:
            if ds_key == "ds1":
                return _slug_for_ds1(cls, id_to_name, infer_ds1_unified_id)
            if ds_key == "ds2":
                return _slug_for_ds2(cls, ds2_slug_map)
            if ds_key == "ds3":
                return _slug_for_ds3(cls, id_to_name)
            return None

        for split in splits:
            img_root = _image_dir(sub, split)
            lab_root = _label_dir(sub, split)
            if img_root is None or lab_root is None:
                continue

            images: list[Path] = []
            for pat in exts:
                images.extend(img_root.glob(pat))

            for img_path in sorted(set(images)):
                lab_path = lab_root / f"{img_path.stem}.txt"
                instances = read_label_instances(lab_path)
                if not instances:
                    continue
                try:
                    with Image.open(img_path) as im:
                        im = im.convert("RGB")
                        iw, ih = im.size
                except OSError:
                    continue

                for i, (cls, cx, cy, w, h) in enumerate(instances):
                    slug = map_cls(cls)
                    if not slug:
                        continue
                    if w * h < min_area:
                        continue
                    x1, y1, x2, y2 = xyxy_pixel(cx, cy, w, h, iw, ih, pad=pad)
                    crop = im.crop((x1, y1, x2, y2))
                    dest_dir = out_root / split / slug
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    out_name = f"{ds_key}_{img_path.stem}_{i}.jpg"
                    crop.save(dest_dir / out_name, quality=jpeg_quality, optimize=True)
                    split_counts[split] += 1
                    slug_counts[slug] += 1

    meta = {
        "raw_root": str(raw_root.resolve()),
        "sources": list(sources),
        "split_counts": dict(split_counts),
        "slug_counts": dict(slug_counts),
        "n_slugs": len(slug_counts),
    }
    (out_root / "dataset_meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return meta
