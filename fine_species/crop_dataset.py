"""Build class-balanced crop folders from raw Roboflow/YOLO exports (fully automated)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml
from PIL import Image

from fine_species.yolo_parse import read_label_instances, xyxy_pixel

_SPLIT_ALIASES = {"valid": ["valid", "val"], "train": ["train"], "test": ["test"]}


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    return s or "class"


def slug_class_name(name: str) -> str:
    """Stable folder name for a dataset class label (shared across sources)."""
    return _slug(name)


def load_class_id_to_name(yaml_path: Path) -> dict[int, str]:
    """Map YOLO class id -> name (required when yaml ``names`` is a dict with gaps)."""
    text = yaml_path.read_text(encoding="utf-8", errors="replace").replace("names: \n", "names:\n")
    data = yaml.safe_load(text)
    names = data.get("names") or []
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(x) for i, x in enumerate(names)}


def load_names_from_yaml(yaml_path: Path) -> list[str]:
    text = yaml_path.read_text(encoding="utf-8", errors="replace").replace("names: \n", "names:\n")
    data = yaml.safe_load(text)
    names = data.get("names") or []
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(x) for x in names]


def _image_dir(raw_dir: Path, split: str) -> Path | None:
    for alias in _SPLIT_ALIASES.get(split, [split]):
        img = raw_dir / alias / "images"
        if img.is_dir():
            return img
    return None


def _label_dir(raw_dir: Path, split: str) -> Path | None:
    for alias in _SPLIT_ALIASES.get(split, [split]):
        lab = raw_dir / alias / "labels"
        if lab.is_dir():
            return lab
    return None


def build_crop_folders(
    raw_dir: Path,
    data_yaml: Path,
    out_root: Path,
    *,
    min_area: float = 0.002,
    pad: float = 0.08,
    splits: tuple[str, ...] = ("train", "valid", "test"),
    jpeg_quality: int = 92,
) -> dict[str, int]:
    """
    Read original class ids from label files; save crops under
    ``out_root/{split}/{slug}/{stem}_{i}.jpg``. No manual renaming.

    ``min_area`` drops tiny boxes (normalized w*h) to reduce garbage crops.
    Returns per-split crop counts.
    """
    id_to_name = load_class_id_to_name(data_yaml)
    out_root = Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    counts: dict[str, int] = {}

    for split in splits:
        img_root = _image_dir(raw_dir, split)
        lab_root = _label_dir(raw_dir, split)
        if img_root is None or lab_root is None:
            continue
        split_counts = 0
        exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.JPG", "*.PNG")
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
                cname = id_to_name.get(cls)
                if not cname:
                    continue
                if w * h < min_area:
                    continue
                x1, y1, x2, y2 = xyxy_pixel(cx, cy, w, h, iw, ih, pad=pad)
                crop = im.crop((x1, y1, x2, y2))
                slug = _slug(cname)
                dest_dir = out_root / split / slug
                dest_dir.mkdir(parents=True, exist_ok=True)
                out_name = f"{img_path.stem}_{i}_{cls}.jpg"
                crop.save(dest_dir / out_name, quality=jpeg_quality, optimize=True)
                split_counts += 1
        counts[split] = split_counts

    meta = {
        "raw_dir": str(raw_dir.resolve()),
        "yaml": str(data_yaml.resolve()),
        "class_names": sorted(frozenset(id_to_name.values())),
        "counts": counts,
    }
    (out_root / "dataset_meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return counts
