"""
Local HTTP server for the farm dashboard: serves ui/ static files plus JSON + images
from data/processed so the browser can show real validation frames with labeled boxes.

Run from repo root (recommended):
  python ui/dashboard_server.py

Then open: http://127.0.0.1:8742/dashboard.html (root / redirects to /dashboard.html).

Railway / Docker: Railway sets the PORT environment variable; bind defaults to 0.0.0.0 when PORT is set.
Use ANIMAL_INTRUDERS_HOST / ANIMAL_INTRUDERS_PORT to override when needed.

Optional model inference (if weights exist on disk):
  set ANIMAL_INTRUDERS_YOLO=path/to/best.pt
Or place weights at results/exp2/weights/best.pt (default search).

Optional second-stage fine species (crop classifier trained via tools/train_fine_classifier.py):
  set ANIMAL_INTRUDERS_FINE_CLF=results/fine_classifier/best.pt
Or place weights at results/fine_classifier/best.pt (default search).
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore

try:
    from config import (
        CLASS_DISPLAY_LABELS,
        CLASS_NAMES,
        CLASS_OVERLAY_LABELS,
        DATA_SYNTHETIC,
        EXP1_CLASS_NAMES,
        LIVE_SIM_JSONL,
        PAPER_BEHAVIOR_CLASS_NAMES,
        UNIFIED_TAXONOMY_NOTE,
    )
except ImportError:
    CLASS_NAMES = [
        "wild_boar",
        "deer",
        "rabbit",
        "rodent",
        "crow",
        "pigeon",
    ]
    CLASS_DISPLAY_LABELS = CLASS_NAMES.copy()
    CLASS_OVERLAY_LABELS = CLASS_NAMES.copy()
    DATA_SYNTHETIC = ROOT / "data" / "synthetic"
    EXP1_CLASS_NAMES = ["dig", "peck", "idle"]
    PAPER_BEHAVIOR_CLASS_NAMES = ["digging", "pecking", "walking", "no_threat"]
    LIVE_SIM_JSONL = ROOT / "results" / "live_sim.jsonl"
    UNIFIED_TAXONOMY_NOTE = ""

PROCESSED = ROOT / "data" / "processed"
SYNTHETIC_ROOT = Path(DATA_SYNTHETIC).resolve() if DATA_SYNTHETIC else (ROOT / "data" / "synthetic").resolve()
SYNTH_BEHAVIORS = ("digging", "pecking", "walking", "no_threat")
VAL_IMAGES = PROCESSED / "valid" / "images"
VAL_LABELS = PROCESSED / "valid" / "labels"
UI_DIR = Path(__file__).resolve().parent
# Railway / containers set PORT and expect binding on all interfaces.
_PORT_RAW = os.environ.get("PORT") or os.environ.get("ANIMAL_INTRUDERS_PORT") or "8742"
PORT = int(_PORT_RAW)
HOST = os.environ.get(
    "ANIMAL_INTRUDERS_HOST",
    "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1",
)

_MODEL = None
_FINE_CLF = None
_FINE_CLF_FAILED = object()


def _resolve_repo_relative(rel: str) -> Path | None:
    rel = (rel or "").strip().replace("\\", "/").lstrip("/")
    if not rel or ".." in rel.split("/"):
        return None
    full = (ROOT / rel).resolve()
    try:
        full.relative_to(ROOT.resolve())
    except ValueError:
        return None
    return full


def _repo_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def read_last_jsonl_row(path: Path) -> dict | None:
    """Return the last complete JSON object in a JSONL file (for live tail)."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            if size == 0:
                return None
            read_size = min(65536, size)
            f.seek(size - read_size)
            block = f.read()
        text = block.decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return None
        return json.loads(lines[-1])
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def _find_default_weights() -> Path | None:
    env = os.environ.get("ANIMAL_INTRUDERS_YOLO")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    for rel in (
        Path("results/exp2/weights/best.pt"),
        Path("results/exp2/weights/last.pt"),
        Path("exp2/baseline_yolov8s/weights/best.pt"),
        Path("exp2/baseline_yolov8s/weights/last.pt"),
        Path("exp2/baseline_yolov5/weights/best.pt"),
        Path("exp2/baseline_yolov5/weights/last.pt"),
        Path("exp2/weights/best.pt"),
    ):
        p = ROOT / rel
        if p.is_file():
            return p
    return None


def _yolo_artifact_status() -> dict[str, object]:
    candidates = [
        ("yolov8s", ROOT / "exp2" / "baseline_yolov8s" / "weights" / "best.pt"),
        ("yolov8s_last", ROOT / "exp2" / "baseline_yolov8s" / "weights" / "last.pt"),
        ("yolov5", ROOT / "exp2" / "baseline_yolov5" / "weights" / "best.pt"),
        ("yolov5_last", ROOT / "exp2" / "baseline_yolov5" / "weights" / "last.pt"),
        ("results_exp2_best", ROOT / "results" / "exp2" / "weights" / "best.pt"),
        ("results_exp2_last", ROOT / "results" / "exp2" / "weights" / "last.pt"),
        ("exp2_best", ROOT / "exp2" / "weights" / "best.pt"),
    ]
    found: list[dict[str, str]] = []
    for name, path in candidates:
        if path.is_file():
            found.append({"name": name, "path": _repo_rel(path)})
    chosen = _find_default_weights()
    return {
        "found": found,
        "chosen_path": _repo_rel(chosen) if chosen else None,
    }


def _find_default_fine_clf() -> Path | None:
    env = os.environ.get("ANIMAL_INTRUDERS_FINE_CLF")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    p = ROOT / "results" / "fine_classifier" / "best.pt"
    if p.is_file():
        return p
    return None


def _find_default_exp1_weights() -> Path | None:
    p = ROOT / "results" / "exp1" / "best_model.pt"
    if p.is_file():
        return p
    return None


def get_fine_classifier():
    """Lazy-load ResNet crop classifier (optional)."""
    global _FINE_CLF
    if _FINE_CLF is _FINE_CLF_FAILED:
        return None
    if _FINE_CLF is not None:
        return _FINE_CLF
    try:
        import torch

        from fine_species.inference import load_classifier
    except ImportError:
        _FINE_CLF = _FINE_CLF_FAILED
        return None
    wp = _find_default_fine_clf()
    if not wp:
        _FINE_CLF = _FINE_CLF_FAILED
        return None
    try:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        clf = load_classifier(wp, device=dev)
        if clf is None:
            _FINE_CLF = _FINE_CLF_FAILED
            return None
        _FINE_CLF = clf
        print(f"[dashboard_server] Fine classifier: {wp}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard_server] Fine classifier failed: {e}", flush=True)
        _FINE_CLF = _FINE_CLF_FAILED
        return None
    return _FINE_CLF


def _pretty_species_label(slug: str) -> str:
    """Turn training slug ``elephant`` / ``blue_jay`` into readable ``Elephant`` / ``Blue Jay``."""
    return str(slug).strip().replace("_", " ").title()


def _enrich_detections_fine(img_path: Path, dets: list[dict]) -> None:
    clf = get_fine_classifier()
    if clf is None or Image is None or not dets:
        return
    try:
        from fine_species.inference import pil_crop_xyxyn

        pil = Image.open(img_path).convert("RGB")
    except Exception:  # noqa: BLE001
        return
    for d in dets:
        xy = d.get("xyxyn")
        if not xy or len(xy) < 4:
            continue
        try:
            crop = pil_crop_xyxyn(pil, [float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3])])
            label, p_fine, _ = clf.predict_pil(crop)
            d["fine_label"] = label
            d["species_name"] = _pretty_species_label(label)
            d["fine_conf"] = round(float(p_fine), 4)
        except Exception:  # noqa: BLE001
            continue


def get_model():
    global _MODEL
    if _MODEL is False:
        return None
    if _MODEL is not None:
        return _MODEL
    if YOLO is None:
        _MODEL = False
        return None
    wp = _find_default_weights()
    if not wp:
        _MODEL = False
        return None
    try:
        _MODEL = YOLO(str(wp))
        print(f"[dashboard_server] YOLO weights: {wp}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard_server] Failed to load YOLO: {e}", flush=True)
        _MODEL = False
        return None
    return _MODEL


def _image_path_for_stem(stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG"):
        cand = VAL_IMAGES / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _read_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Return list of (cls, xc, yc, w, h) normalized YOLO."""
    out: list[tuple[int, float, float, float, float]] = []
    if not label_path.is_file():
        return out
    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return out
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            c = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            continue
        out.append((c, xc, yc, w, h))
    return out


def _xyxyn_from_yolo_line(
    xc: float, yc: float, w: float, h: float
) -> tuple[float, float, float, float]:
    x1 = max(0.0, min(1.0, xc - w / 2))
    y1 = max(0.0, min(1.0, yc - h / 2))
    x2 = max(0.0, min(1.0, xc + w / 2))
    y2 = max(0.0, min(1.0, yc + h / 2))
    return x1, y1, x2, y2


def _vision_from_boxes(boxes: list[tuple[int, float, float, float, float]]) -> dict:
    """Softmax over detection counts; conf=1 for GT boxes."""
    ncls = len(CLASS_NAMES)
    counts = [0.0] * ncls
    for cls, *_ in boxes:
        if 0 <= cls < ncls:
            counts[cls] += 1.0
    total = sum(counts)
    if total <= 0:
        p = [1.0 / ncls] * ncls
    else:
        p = [c / total for c in counts]
    k = max(range(ncls), key=lambda i: p[i])
    return {
        "softmax": p,
        "argmax": CLASS_NAMES[k],
        "max_p": max(p),
        "boar": p[0],
        "crow": p[4],
    }


def _role_for_class(cls: int) -> str:
    if 0 <= cls < len(CLASS_DISPLAY_LABELS):
        return str(CLASS_DISPLAY_LABELS[cls])
    return "unknown class"


def _osd_for_class(cls: int) -> str:
    if 0 <= cls < len(CLASS_OVERLAY_LABELS):
        return str(CLASS_OVERLAY_LABELS[cls])
    return "unknown"


def _iso_mtime(path: Path) -> str | None:
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except OSError:
        return None


def _fine_species_debug(dets: list[dict]) -> dict[str, int]:
    """Per-frame counts for UI/API: how many boxes got a fine species label vs coarse only."""
    n = len(dets)
    with_fine = sum(1 for d in dets if d.get("fine_label"))
    return {
        "detection_count": n,
        "fine_species_labeled": with_fine,
        "coarse_only_boxes": n - with_fine,
    }


def _detection_summary(dets: list[dict]) -> str:
    if not dets:
        return "no detections"
    ctr: Counter[str] = Counter()
    for d in dets:
        cid = int(d.get("class_id", -1))
        ctr[_osd_for_class(cid)] += 1
    parts = [f"{lab}×{n}" for lab, n in ctr.most_common()]
    return ", ".join(parts)


def _aux_species_summary(dets: list[dict]) -> str:
    ctr: Counter[str] = Counter()
    for d in dets:
        fl = d.get("fine_label")
        if fl:
            ctr[_pretty_species_label(str(fl))] += 1
    if not ctr:
        return "no auxiliary species labels"
    parts = [f"{lab}×{n}" for lab, n in ctr.most_common()]
    return ", ".join(parts)


def _attach_roles(dets: list[dict]) -> None:
    for d in dets:
        cid = int(d.get("class_id", -1))
        d["role"] = _role_for_class(cid)
        d["osd_label"] = _osd_for_class(cid)
        d["model_class"] = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid)


def _vision_from_behavior(behavior: str) -> dict:
    """Soft proxy for fusion demo when only SDXL folder name is ground truth."""
    n = len(CLASS_NAMES)
    p = [0.04] * n
    b = (behavior or "").lower()
    if b == "digging":
        p[0], p[4] = 0.62, 0.12
    elif b == "pecking":
        p[4], p[0] = 0.58, 0.12
    elif b == "walking":
        p[1], p[2], p[5] = 0.28, 0.22, 0.18
    else:
        p[5], p[2], p[1] = 0.35, 0.2, 0.15
    s = sum(p) + 1e-9
    p = [x / s for x in p]
    k = max(range(n), key=lambda i: p[i])
    return {
        "softmax": p,
        "argmax": CLASS_NAMES[k],
        "max_p": max(p),
        "boar": p[0],
        "crow": p[4],
    }


def _geo_from_behavior(behavior: str) -> float:
    b = (behavior or "").lower()
    if b == "digging":
        return 0.82
    if b == "pecking":
        return 0.38
    if b == "walking":
        return 0.44
    return 0.16


def _geo_stub_from_stem(stem: str) -> float:
    """Deterministic proxy 0–1 when no live geophone stream (transparent to UI)."""
    h = 0
    for ch in stem:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return 0.12 + (h % 7400) / 10000.0 * 0.55


def sample_processed_frame(use_yolo: bool) -> dict:
    if not VAL_LABELS.is_dir() or not VAL_IMAGES.is_dir():
        return {"error": "Missing data/processed/valid/images or labels"}

    label_files = [p for p in VAL_LABELS.glob("*.txt")]
    if not label_files:
        return {"error": "No label files in valid/labels"}

    label_path = random.choice(label_files)
    stem = label_path.stem
    img_path = _image_path_for_stem(stem)
    if not img_path:
        return {"error": f"No image for label stem {stem}"}

    iw, ih = 640, 480
    if Image is not None:
        try:
            with Image.open(img_path) as im:
                iw, ih = im.size
        except Exception:  # noqa: BLE001
            pass

    mode = "labels"
    dets: list[dict] = []

    model = get_model() if use_yolo else None
    if model is not None:
        mode = "yolo"
        try:
            res = model.predict(str(img_path), verbose=False, imgsz=640)[0]
            names = res.names if hasattr(res, "names") else {i: CLASS_NAMES[i] for i in range(len(CLASS_NAMES))}
            if res.boxes is not None and len(res.boxes):
                xyxyn = res.boxes.xyxyn.cpu().tolist()
                cls = res.boxes.cls.cpu().tolist()
                conf = res.boxes.conf.cpu().tolist()
                for i in range(len(cls)):
                    c = int(cls[i])
                    x1, y1, x2, y2 = map(float, xyxyn[i])
                    dets.append(
                        {
                            "class_id": c,
                            "name": names.get(c, CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c)),
                            "conf": float(conf[i]),
                            "xyxyn": [x1, y1, x2, y2],
                        }
                    )
        except Exception as e:  # noqa: BLE001
            return {"error": f"YOLO predict failed: {e}", "image_stem": stem}
    else:
        for cls, xc, yc, w, h in _read_yolo_labels(label_path):
            x1, y1, x2, y2 = _xyxyn_from_yolo_line(xc, yc, w, h)
            name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else str(cls)
            dets.append(
                {
                    "class_id": cls,
                    "name": name,
                    "conf": 1.0,
                    "xyxyn": [x1, y1, x2, y2],
                }
            )

    _attach_roles(dets)
    _enrich_detections_fine(img_path, dets)

    # Vision stats from boxes (YOLO: conf-weighted; labels: equal weight per box)
    ncls = len(CLASS_NAMES)
    if mode == "yolo" and dets:
        wsum = [0.0] * ncls
        for d in dets:
            c = int(d["class_id"])
            if 0 <= c < ncls:
                wsum[c] += float(d["conf"])
        s = sum(wsum) + 1e-9
        p = [x / s for x in wsum]
        k = max(range(ncls), key=lambda i: p[i])
        vision = {
            "softmax": p,
            "argmax": CLASS_NAMES[k],
            "max_p": max(p),
            "boar": p[0],
            "crow": p[4],
        }
    elif dets:
        yolo_lines = []
        for d in dets:
            x1, y1, x2, y2 = d["xyxyn"]
            xc = (x1 + x2) / 2
            yc = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1
            yolo_lines.append((int(d["class_id"]), xc, yc, w, h))
        vision = _vision_from_boxes(yolo_lines)
    else:
        vision = _vision_from_boxes([])

    rel_img = f"valid/images/{img_path.name}"
    geo_dig = _geo_stub_from_stem(stem)

    fine_loaded = get_fine_classifier() is not None
    return {
        "frame_kind": "processed",
        "behavior": None,
        "mode": mode,
        "image": f"/media/{rel_img.replace(chr(92), '/')}",
        "image_stem": stem,
        "source_file_mtime": _iso_mtime(img_path),
        "imagew": iw,
        "imageh": ih,
        "detections": dets,
        "detection_summary": _detection_summary(dets),
        "aux_species_summary": _aux_species_summary(dets),
        "fine_classifier_loaded": fine_loaded,
        "fine_species_debug": _fine_species_debug(dets),
        "vision": vision,
        "geo_dig": geo_dig,
        "geo_note": "Stub from frame id (no live geophone). Install hardware + API to replace.",
        "provenance": {
            "vision_boxes": "yolo_predictions" if mode == "yolo" else "ground_truth_labels",
            "species_labels": "auxiliary_crop_classifier" if fine_loaded else "coarse_detector_only",
            "geophone": "filename_hash_stub",
        },
        "class_names": list(CLASS_NAMES),
        "class_display_labels": list(CLASS_DISPLAY_LABELS),
        "class_overlay_labels": list(CLASS_OVERLAY_LABELS),
        "taxonomy_note": UNIFIED_TAXONOMY_NOTE,
    }


def _collect_synthetic_images() -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if not SYNTHETIC_ROOT.is_dir():
        return out
    for sub in SYNTH_BEHAVIORS:
        d = SYNTHETIC_ROOT / sub
        if not d.is_dir():
            continue
        for pat in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.PNG", "*.JPG"):
            for p in d.glob(pat):
                if p.is_file():
                    out.append((sub, p))
    return out


def sample_synthetic_frame(use_yolo: bool) -> dict:
    pool = _collect_synthetic_images()
    if not pool:
        return {
            "error": "No SDXL images under data/synthetic/{digging,pecking,walking,no_threat}. "
            "Copy Colab outputs there to drive behavior from real folder names.",
        }

    behavior, img_path = random.choice(pool)
    stem = img_path.stem
    iw, ih = 640, 480
    if Image is not None:
        try:
            with Image.open(img_path) as im:
                iw, ih = im.size
        except Exception:  # noqa: BLE001
            pass

    mode = "synthetic_folder"
    dets: list[dict] = []
    model = get_model() if use_yolo else None
    if model is not None:
        try:
            res = model.predict(str(img_path), verbose=False, imgsz=640)[0]
            names = res.names if hasattr(res, "names") else {i: CLASS_NAMES[i] for i in range(len(CLASS_NAMES))}
            if res.boxes is not None and len(res.boxes):
                mode = "synthetic_folder+yolo"
                xyxyn = res.boxes.xyxyn.cpu().tolist()
                cls = res.boxes.cls.cpu().tolist()
                conf = res.boxes.conf.cpu().tolist()
                for i in range(len(cls)):
                    c = int(cls[i])
                    x1, y1, x2, y2 = map(float, xyxyn[i])
                    dets.append(
                        {
                            "class_id": c,
                            "name": names.get(c, CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c)),
                            "conf": float(conf[i]),
                            "xyxyn": [x1, y1, x2, y2],
                        }
                    )
        except Exception as e:  # noqa: BLE001
            return {"error": f"YOLO on synthetic failed: {e}", "image_stem": stem}

    _attach_roles(dets)
    _enrich_detections_fine(img_path, dets)

    if dets:
        ncls = len(CLASS_NAMES)
        wsum = [0.0] * ncls
        for d in dets:
            c = int(d["class_id"])
            if 0 <= c < ncls:
                wsum[c] += float(d["conf"])
        s = sum(wsum) + 1e-9
        p = [x / s for x in wsum]
        k = max(range(ncls), key=lambda i: p[i])
        vision = {
            "softmax": p,
            "argmax": CLASS_NAMES[k],
            "max_p": max(p),
            "boar": p[0],
            "crow": p[4],
        }
    else:
        vision = _vision_from_behavior(behavior)

    rel = f"{behavior}/{img_path.name}".replace("\\", "/")
    geo_dig = _geo_from_behavior(behavior)

    fine_loaded = get_fine_classifier() is not None
    return {
        "frame_kind": "synthetic",
        "behavior": behavior,
        "mode": mode,
        "image": f"/synmedia/{rel}",
        "image_stem": stem,
        "source_file_mtime": _iso_mtime(img_path),
        "imagew": iw,
        "imageh": ih,
        "detections": dets,
        "detection_summary": _detection_summary(dets),
        "aux_species_summary": _aux_species_summary(dets),
        "fine_classifier_loaded": fine_loaded,
        "fine_species_debug": _fine_species_debug(dets),
        "vision": vision,
        "geo_dig": geo_dig,
        "geo_note": "Dig signal derived from SDXL folder name (digging/pecking/…) — not a physical geophone.",
        "vision_note": (
            "Species bars use YOLO boxes if enabled; otherwise a fixed blend tied to the folder "
            "so fusion reacts to digging vs no_threat."
        ),
        "provenance": {
            "vision_boxes": "yolo_predictions" if dets else "none",
            "species_labels": "auxiliary_crop_classifier" if (fine_loaded and dets) else "folder_proxy_or_detector_only",
            "geophone": "synthetic_behavior_folder_proxy",
            "behavior": "synthetic_folder_ground_truth",
        },
        "class_names": list(CLASS_NAMES),
        "class_display_labels": list(CLASS_DISPLAY_LABELS),
        "class_overlay_labels": list(CLASS_OVERLAY_LABELS),
        "taxonomy_note": UNIFIED_TAXONOMY_NOTE,
    }


def sample_frame(use_yolo: bool, source: str) -> dict:
    src = (source or "processed").lower()
    if src == "synthetic":
        return sample_synthetic_frame(use_yolo=use_yolo)
    return sample_processed_frame(use_yolo=use_yolo)


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), fmt % args))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", ""):
            self.send_response(302)
            self.send_header("Location", "/dashboard.html")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return

        if path == "/api/health":
            n_syn = len(_collect_synthetic_images())
            sim_path = Path(LIVE_SIM_JSONL).resolve()
            sim_ok = sim_path.is_file() and sim_path.stat().st_size > 0
            fine_ok = get_fine_classifier() is not None
            fine_wp = _find_default_fine_clf()
            yolo_wp = _find_default_weights()
            yolo_artifacts = _yolo_artifact_status()
            exp1_wp = _find_default_exp1_weights()
            self._send_json(
                {
                    "ok": True,
                    "processed": PROCESSED.is_dir(),
                    "yolo_loaded": get_model() is not None,
                    "yolo_weights_path": _repo_rel(yolo_wp) if yolo_wp else None,
                    "yolo_artifacts": yolo_artifacts["found"],
                    "yolo_chosen_path": yolo_artifacts["chosen_path"],
                    "fine_classifier_loaded": fine_ok,
                    "fine_classifier_weights_path": _repo_rel(fine_wp) if fine_wp else None,
                    "exp1_available": exp1_wp is not None,
                    "exp1_weights_path": _repo_rel(exp1_wp) if exp1_wp else None,
                    "exp1_class_names": list(EXP1_CLASS_NAMES),
                    "paper_behavior_class_names": list(PAPER_BEHAVIOR_CLASS_NAMES),
                    "synthetic_images": n_syn,
                    "taxonomy_note": UNIFIED_TAXONOMY_NOTE,
                    "class_names": list(CLASS_NAMES),
                    "class_display_labels": list(CLASS_DISPLAY_LABELS),
                    "class_overlay_labels": list(CLASS_OVERLAY_LABELS),
                    "sim_jsonl": _repo_rel(sim_path),
                    "sim_has_rows": sim_ok,
                }
            )
            return

        if path == "/api/sim_tick":
            qs = parse_qs(parsed.query or "")
            rel_q = (qs.get("path", [""])[0] or "").strip() or "results/live_sim.jsonl"
            sim_file = _resolve_repo_relative(rel_q)
            if not sim_file:
                self._send_json({"ok": False, "message": "Invalid sim path"})
                return
            row = read_last_jsonl_row(sim_file)
            if row is None:
                self._send_json(
                    {
                        "ok": False,
                        "message": "No rows yet. Run: python simulation/farm_simulator.py --stream-jsonl results/live_sim.jsonl",
                        "path": _repo_rel(sim_file),
                    }
                )
                return
            self._send_json({"ok": True, "event": row, "path": _repo_rel(sim_file)})
            return

        if path == "/api/next_frame":
            qs = parse_qs(parsed.query or "")
            use_yolo = (qs.get("yolo", ["0"])[0] or "0").lower() in ("1", "true", "yes")
            source = (qs.get("source", ["processed"])[0] or "processed").strip()
            payload = sample_frame(use_yolo=use_yolo, source=source)
            self._send_json(payload)
            return

        if path.startswith("/synmedia/"):
            rel = unquote(path[len("/synmedia/") :].lstrip("/"))
            rel = rel.replace("/", os.sep)
            full = (SYNTHETIC_ROOT / rel).resolve()
            try:
                full.relative_to(SYNTHETIC_ROOT.resolve())
            except ValueError:
                self.send_error(403, "Forbidden")
                return
            if not full.is_file():
                self.send_error(404, "Not found")
                return
            ext = full.suffix.lower()
            ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}.get(
                ext, "application/octet-stream"
            )
            data = full.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/media/"):
            rel = unquote(path[len("/media/") :].lstrip("/"))
            rel = rel.replace("/", os.sep)
            full = (PROCESSED / rel).resolve()
            try:
                full.relative_to(PROCESSED.resolve())
            except ValueError:
                self.send_error(403, "Forbidden")
                return
            if not full.is_file():
                self.send_error(404, "Not found")
                return
            ext = full.suffix.lower()
            ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}.get(
                ext, "application/octet-stream"
            )
            data = full.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        return SimpleHTTPRequestHandler.do_GET(self)

    def _send_json(self, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    os.chdir(UI_DIR)
    if _find_default_fine_clf():
        get_fine_classifier()
        if get_fine_classifier() is not None:
            print(
                "[dashboard_server] Auxiliary crop-species model loaded (exploratory labels on detector boxes).",
                flush=True,
            )
        else:
            print("[dashboard_server] Fine classifier weights found but failed to load (check torch).", flush=True)
    else:
        print(
            "[dashboard_server] No results/fine_classifier/best.pt — dashboard uses detector classes only.",
            flush=True,
        )
    httpd = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    print(f"Serving dashboard at http://{HOST}:{PORT}/dashboard.html", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)


if __name__ == "__main__":
    main()
