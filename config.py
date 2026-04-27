"""Shared paths and class definitions for AgriDetect / Animal Intruders."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SYNTHETIC = ROOT / "data" / "synthetic"

RESULTS = ROOT / "results"

# Append-only stream for dashboard "MAS simulator" tail (see simulation/farm_simulator.py).
LIVE_SIM_JSONL = RESULTS / "live_sim.jsonl"

# Unified 6-class head (PAAMS guide target names). These strings are what YOLO
# was trained on — keep indices stable if you load existing weights.
CLASS_NAMES = [
    "wild_boar",
    "deer",
    "rabbit",
    "rodent",
    "crow",
    "pigeon",
]

# Human-readable descriptions for the current local detector classes.
# The paper target remains the 6 species in CLASS_NAMES, but the local merged
# training data still pools several non-paper animals into these ids.
CLASS_DISPLAY_LABELS = [
    "Paper target wild_boar (local weights also absorb pig/cow/sheep-style intruders)",
    "Paper target deer (local weights still pool other large mammals)",
    "Paper target rabbit / hare",
    "Paper target rodent (local weights also absorb some small mammals)",
    "Paper target crow / corvid",
    "Paper target pigeon (local weights also absorb other small birds)",
]

# Short overlay labels for the current local detector outputs.
CLASS_OVERLAY_LABELS = [
    "wild_boar*",
    "deer*",
    "rabbit",
    "rodent*",
    "crow",
    "pigeon*",
]

UNIFIED_TAXONOMY_NOTE = (
    "Paper target taxonomy is 6 species: wild_boar, deer, rabbit, rodent, crow, pigeon. "
    "Current local merged detector weights are not yet paper-pure: some non-paper animals are still pooled into these ids "
    "(for example elephant -> deer, duck -> pigeon). "
    "Any second-stage crop-species name is auxiliary and not the primary paper metric."
)

# Single global split after pooling all sources (train / val / test)
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # must sum to 1.0
SPLIT_SEED = 42

# Zip files shipped in repo root (Stage 1 unpack source)
DATASET_ZIPS = {
    "ds1": ROOT / "Animal.v1-animals.yolov8-obb.zip",
    "ds2": ROOT / "Animals Dataset.v3i.yolov8-obb.zip",
    "ds3": ROOT / "Project one Wildlife system.v1i.yolov8.zip",
}

RAW_SUBDIRS = ("ds1", "ds2", "ds3")

# ds2 raw class id -> fine-crop folder slug (multi-dataset export in tools/build_fine_crops_multi.py).
# Slugs align with ds3 / Open-Images style names where possible (e.g. elephant, deer).
DS2_RAW_TO_FINE_SLUG: dict[int, str] = {
    0: "bird",
    1: "cat",
    2: "cow",
    3: "deer",
    4: "dog",
    5: "elephant",
    6: "giraffe",
    7: "pig",
    8: "sheep",
}

# ds2: Telkom Animals Dataset.v3i — map every class so all images contribute
DS2_CLASS_TO_UNIFIED = {
    0: 5,  # Bird -> pigeon
    1: 3,  # Cat -> rodent / small-mammal proxy
    2: 0,  # Cow -> livestock / wild_boar bucket
    3: 1,  # Deer
    4: 3,  # Dog
    5: 1,  # Elephant -> large herbivore
    6: 1,  # Giraffe
    7: 0,  # Pig -> wild_boar
    8: 0,  # Sheep -> livestock bucket
}

# ds3: Project one Wildlife — map every class
DS3_CLASS_TO_UNIFIED = {
    0: 3,  # Badger
    1: 5,  # Bird
    2: 0,  # Boar
    3: 3,  # Cat
    4: 1,  # Cheetah -> large wildlife
    5: 5,  # Chicken
    6: 0,  # Cow
    7: 1,  # Deer
    8: 3,  # Dog
    9: 5,  # Duck
    10: 1,  # Elephant
    11: 3,  # Fox
    12: 5,  # Geese
    13: 1,  # Giraffe
    14: 5,  # Goosling
    15: 1,  # Lion
    16: 3,  # Mouse
    17: 2,  # Rabbit
    18: 1,  # Rhino
    19: 0,  # Sheep
    20: 1,  # Zebra
}

EXP1 = {
    "epochs": 25,
    "learning_rate": 1e-3,
    "n_per_class": 2000,
    "dropout_rate": 0.3,
    "sample_rate": 1000,
    "duration_s": 2.0,
    "val_fraction": 0.15,
    "seed": 42,
}

# Geophone waveform classes for Exp1 (1D-CNN), now aligned to the paper's
# 4-class behavior vocabulary.
EXP1_CLASS_NAMES = ["digging", "pecking", "walking", "no_threat"]

# Legacy 3-class checkpoint vocabulary kept for backward compatibility only.
EXP1_LEGACY_CLASS_NAMES = ["dig", "peck", "idle"]

# Paper target behavior taxonomy for the next experiment pass.
PAPER_BEHAVIOR_CLASS_NAMES = ["digging", "pecking", "walking", "no_threat"]

# Current bridge from the 3-class geophone baseline to the 4-class paper wording.
# Exp1 does not yet model "walking" separately; idle maps to paper no_threat.
EXP1_TO_PAPER_BEHAVIOR = {
    "dig": "digging",
    "peck": "pecking",
    "idle": "no_threat",
    "digging": "digging",
    "pecking": "pecking",
    "walking": "walking",
    "no_threat": "no_threat",
}

EXP1_BEHAVIOR_NOTE = (
    "Exp1 is the geophone behavior model. Older checkpoints may use the legacy "
    "3-class baseline (dig, peck, idle), while the current training path uses "
    "the 4-class paper vocabulary: digging, pecking, walking, no_threat."
)

FUSION_CONFIGS = {
    "A": {"key": "A_Vision", "label": "A Vision-only"},
    "B": {"key": "B_Geo", "label": "B Geophone-only"},
    "C": {"key": "C_Rule", "label": "C Rule fusion 0.5/0.5"},
    "D": {"key": "D_RF", "label": "D Learned / coordinator fusion"},
}

DCS_SEMANTICS_NOTE = (
    "DCS is a binary threat-confidence score (0-100), not a direct 4-class behavior prediction. "
    "Configs A-D compare vision-only, geophone-only, rule fusion, and learned/coordinator fusion."
)

DCS_ALERT_THRESHOLD = 55
