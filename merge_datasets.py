"""
Stage 1: Build data/processed from unpacked Roboflow exports.

- Converts OBB / segmentation polygons to axis-aligned YOLO (class cx cy w h).
- Remaps to six unified classes (config.CLASS_NAMES).
- Uses every image under each split (empty label file if no boxes map).
- Pools train+valid+test from all sources, shuffles with SPLIT_SEED, then splits
  train/valid/test by SPLIT_FRACTIONS (default 70% / 15% / 15%).
"""

from __future__ import annotations

import random
import re
import shutil
import zipfile
from pathlib import Path

import yaml

from config import (
    CLASS_NAMES,
    DATA_PROCESSED,
    DATA_RAW,
    DATASET_ZIPS,
    DS2_CLASS_TO_UNIFIED,
    DS3_CLASS_TO_UNIFIED,
    RAW_SUBDIRS,
    ROOT,
    SPLIT_FRACTIONS,
    SPLIT_SEED,
)


def _clip_xywh(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    x1, y1 = cx - w / 2, cy - h / 2
    x2, y2 = cx + w / 2, cy + h / 2
    x1, x2 = max(0.0, min(x1, x2)), min(1.0, max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
    if x2 - x1 < 1e-6 or y2 - y1 < 1e-6:
        return cx, cy, max(w, 1e-3), max(h, 1e-3)
    cx2, cy2 = (x1 + x2) / 2, (y1 + y2) / 2
    return cx2, cy2, x2 - x1, y2 - y1


def _aabb_from_points(xs: list[float], ys: list[float]) -> tuple[float, float, float, float]:
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    w, h = maxx - minx, maxy - miny
    if w < 1e-6:
        w = 1e-3
    if h < 1e-6:
        h = 1e-3
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    return _clip_xywh(cx, cy, w, h)


def _name_tokens(name: str) -> set[str]:
    return set(re.findall(r"[a-z]+", name.lower()))


def infer_ds1_unified_id(class_name: str) -> int | None:
    """Map Open-Images-style class names to unified 0..5 or None (drop box)."""
    t = _name_tokens(class_name)
    n = class_name.lower()

    bad_tokens = {
        "human",
        "man",
        "woman",
        "boy",
        "girl",
        "people",
        "person",
        "child",
        "baby",
        "face",
        "hair",
        "hand",
        "foot",
        "arm",
        "leg",
        "head",
        "eye",
        "nose",
        "mouth",
        "ear",
        "car",
        "truck",
        "bus",
        "vehicle",
        "bicycle",
        "motorcycle",
        "boat",
        "airplane",
        "train",
        "building",
        "house",
        "furniture",
        "chair",
        "table",
        "laptop",
        "phone",
        "keyboard",
        "monitor",
        "clothing",
        "shoe",
        "glasses",
        "food",
        "fruit",
        "drink",
        "bottle",
        "toy",
        "ball",
        "book",
        "insect",
        "butterfly",
        "beetle",
        "spider",
        "crustacean",
        "snail",
        "fish",
        "shark",
        "whale",
        "dolphin",
        "squid",
        "jellyfish",
        "plant",
        "flower",
        "tree",
        "grass",
        "vegetable",
    }
    if bad_tokens & t:
        return None
    bad_substrings = (
        "human ",
        "human-",
        "motor vehicle",
        "fast food",
        "computer ",
        "sports ",
    )
    if any(s in n for s in bad_substrings):
        return None

    if {"rabbit"} & t or {"hare"} & t:
        return 2
    rodents = {
        "mouse",
        "rat",
        "squirrel",
        "hamster",
        "beaver",
        "porcupine",
        "hedgehog",
        "badger",
        "raccoon",
        "skunk",
        "mole",
        "chipmunk",
        "gerbil",
        "ferret",
        "otter",
    }
    if rodents & t:
        return 3

    livestock = {
        "pig",
        "boar",
        "hog",
        "swine",
        "cattle",
        "cow",
        "bull",
        "buffalo",
        "bison",
        "sheep",
        "goat",
        "yak",
        "warthog",
        "tapir",
        "alpaca",
        "camel",
        "llama",
    }
    if livestock & t:
        return 0

    large_herb = {
        "deer",
        "antelope",
        "gazelle",
        "giraffe",
        "elk",
        "moose",
        "reindeer",
        "horse",
        "zebra",
        "elephant",
        "rhinoceros",
        "hippopotamus",
    }
    if large_herb & t:
        return 1

    large_carn = {"lion", "tiger", "bear", "cheetah", "leopard", "jaguar", "hyena", "panda"}
    if large_carn & t:
        return 1

    canids_felids = {"dog", "cat", "fox", "wolf", "coyote"}
    if canids_felids & t:
        return 3

    primates = {"monkey", "ape", "gorilla", "chimpanzee", "orangutan", "baboon", "lemur"}
    if primates & t:
        return 3

    marsupials = {"kangaroo", "koala", "wallaby", "wombat"}
    if marsupials & t:
        return 1

    raptors_corvids = {
        "eagle",
        "falcon",
        "hawk",
        "owl",
        "vulture",
        "raven",
        "crow",
        "magpie",
        "osprey",
        "kite",
        "buzzard",
        "harrier",
        "cormorant",
        "stork",
        "heron",
        "pelican",
        "woodpecker",
        "kingfisher",
        "jay",
    }
    if raptors_corvids & t:
        return 4

    if "bat" in t:
        return 4

    birds_other = {
        "bird",
        "duck",
        "goose",
        "chicken",
        "turkey",
        "pigeon",
        "dove",
        "parrot",
        "hummingbird",
        "ostrich",
        "penguin",
        "canary",
        "swan",
        "flamingo",
        "seagull",
    }
    if birds_other & t or "hummingbird" in n:
        return 5

    if {"mammal"}.issubset(t) or "mammal" in n:
        return 1

    if {"carnivore"}.issubset(t) or "carnivore" in n:
        return 1

    return None


def load_ds1_class_map(raw_yaml: Path) -> dict[int, int | None]:
    text = raw_yaml.read_text(encoding="utf-8", errors="replace").replace("names: \n", "names:\n")
    data = yaml.safe_load(text)
    names = data.get("names") or {}
    out: dict[int, int | None] = {}
    if isinstance(names, dict):
        for k, v in names.items():
            idx = int(k)
            out[idx] = infer_ds1_unified_id(str(v))
    return out


def _parse_yolo_line(
    parts: list[str],
    class_map: dict[int, int | None],
) -> list[tuple[int, float, float, float, float]]:
    if not parts:
        return []
    try:
        cls = int(float(parts[0]))
    except ValueError:
        return []
    if cls not in class_map or class_map[cls] is None:
        return []
    new_cls = int(class_map[cls])

    nums = [float(x) for x in parts[1:]]
    n = len(nums)

    if n == 4:
        cx, cy, w, h = nums
        cx, cy, w, h = _clip_xywh(cx, cy, w, h)
        return [(new_cls, cx, cy, w, h)]

    if n == 8:
        xs, ys = nums[0::2], nums[1::2]
        cx, cy, w, h = _aabb_from_points(xs, ys)
        return [(new_cls, cx, cy, w, h)]

    if n >= 6 and n % 2 == 0:
        xs, ys = nums[0::2], nums[1::2]
        cx, cy, w, h = _aabb_from_points(xs, ys)
        return [(new_cls, cx, cy, w, h)]

    return []


def _split_aliases(split: str) -> list[str]:
    if split == "valid":
        return ["valid", "val"]
    return [split]


def _label_dir(raw_dir: Path, split: str) -> Path | None:
    for alias in _split_aliases(split):
        lab = raw_dir / alias / "labels"
        if lab.is_dir():
            return lab
    return None


def _image_dir(raw_dir: Path, split: str) -> Path | None:
    for alias in _split_aliases(split):
        img = raw_dir / alias / "images"
        if img.is_dir():
            return img
    return None


def _find_label_for_image(img_path: Path, split: str, raw_dir: Path) -> Path | None:
    lab_root = _label_dir(raw_dir, split)
    if lab_root is None:
        return None
    cand = lab_root / f"{img_path.stem}.txt"
    return cand if cand.is_file() else None


def _collect_lines_from_label(
    label_path: Path | None,
    class_map: dict[int, int | None],
) -> list[str]:
    if label_path is None or not label_path.is_file():
        return []
    try:
        text = label_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    new_lines: list[str] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        for new_cls, cx, cy, w, h in _parse_yolo_line(parts, class_map):
            new_lines.append(f"{new_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return new_lines


def ensure_raw_unpacked() -> None:
    for key in RAW_SUBDIRS:
        target = DATA_RAW / key
        train_dir = target / "train" / "images"
        if train_dir.is_dir() and any(train_dir.iterdir()):
            continue
        zip_path = DATASET_ZIPS.get(key)
        if zip_path is None or not zip_path.is_file():
            raise FileNotFoundError(f"Missing zip for {key}: {zip_path}")
        target.mkdir(parents=True, exist_ok=True)
        print(f"Unpacking {zip_path.name} -> {target} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target)


def build_processed() -> None:
    ensure_raw_unpacked()

    ds1_yaml = DATA_RAW / "ds1" / "data.yaml"
    if not ds1_yaml.is_file():
        raise FileNotFoundError(ds1_yaml)
    ds1_map = load_ds1_class_map(ds1_yaml)

    maps: tuple[tuple[str, dict[int, int | None]], ...] = (
        ("ds1", ds1_map),
        ("ds2", DS2_CLASS_TO_UNIFIED),
        ("ds3", DS3_CLASS_TO_UNIFIED),
    )

    records: list[tuple[str, Path, list[str]]] = []

    for ds_idx, (ds_name, class_map) in enumerate(maps):
        raw_dir = DATA_RAW / ds_name
        if not raw_dir.is_dir():
            raise FileNotFoundError(raw_dir)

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
                lines = _collect_lines_from_label(lbl, class_map)
                out_stem = f"ds{ds_idx}_{split}_{img_path.stem}"
                out_name = f"{out_stem}{img_path.suffix.lower()}"
                records.append((out_name, img_path, lines))

    if abs(sum(SPLIT_FRACTIONS) - 1.0) > 1e-6:
        raise ValueError("SPLIT_FRACTIONS must sum to 1.0")

    rng = random.Random(SPLIT_SEED)
    rng.shuffle(records)

    n = len(records)
    n_train = int(n * SPLIT_FRACTIONS[0])
    n_val = int(n * SPLIT_FRACTIONS[1])
    n_test = n - n_train - n_val
    print(
        f"Pool size: {n}  -> train {n_train} ({n_train/n:.1%}), "
        f"valid {n_val} ({n_val/n:.1%}), test {n_test} ({n_test/n:.1%})"
    )

    if DATA_PROCESSED.exists():
        shutil.rmtree(DATA_PROCESSED)
    for split in ("train", "valid", "test"):
        (DATA_PROCESSED / split / "images").mkdir(parents=True, exist_ok=True)
        (DATA_PROCESSED / split / "labels").mkdir(parents=True, exist_ok=True)

    train_slice = records[:n_train]
    val_slice = records[n_train : n_train + n_val]
    test_slice = records[n_train + n_val :]

    empty_train = 0
    for bucket, name in (
        (train_slice, "train"),
        (val_slice, "valid"),
        (test_slice, "test"),
    ):
        out_img = DATA_PROCESSED / name / "images"
        out_lbl = DATA_PROCESSED / name / "labels"
        for out_name, src_img, lines in bucket:
            shutil.copy2(src_img, out_img / out_name)
            stem = Path(out_name).stem
            lbl_path = out_lbl / f"{stem}.txt"
            if lines:
                lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            else:
                lbl_path.write_text("", encoding="utf-8")
                if name == "train":
                    empty_train += 1

    print(f"Wrote {n} images under {DATA_PROCESSED}")
    print(f"Train images with empty labels (background): {empty_train}")


def main() -> None:
    print("ROOT:", ROOT)
    print("Classes:", CLASS_NAMES)
    print("Split:", SPLIT_FRACTIONS, "seed", SPLIT_SEED)
    build_processed()


if __name__ == "__main__":
    main()
