"""Parse YOLO label lines to (cls, cx, cy, w, h) without remapping class ids."""

from __future__ import annotations


def clip_xywh(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    x1, y1 = cx - w / 2, cy - h / 2
    x2, y2 = cx + w / 2, cy + h / 2
    x1, x2 = max(0.0, min(x1, x2)), min(1.0, max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
    if x2 - x1 < 1e-6 or y2 - y1 < 1e-6:
        return cx, cy, max(w, 1e-3), max(h, 1e-3)
    cx2, cy2 = (x1 + x2) / 2, (y1 + y2) / 2
    return cx2, cy2, x2 - x1, y2 - y1


def aabb_from_points(xs: list[float], ys: list[float]) -> tuple[float, float, float, float]:
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    w, h = maxx - minx, maxy - miny
    if w < 1e-6:
        w = 1e-3
    if h < 1e-6:
        h = 1e-3
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    return clip_xywh(cx, cy, w, h)


def parse_yolo_line_raw(parts: list[str]) -> list[tuple[int, float, float, float, float]]:
    if not parts:
        return []
    try:
        cls = int(float(parts[0]))
    except ValueError:
        return []
    nums = [float(x) for x in parts[1:]]
    n = len(nums)
    if n == 4:
        cx, cy, w, h = nums
        cx, cy, w, h = clip_xywh(cx, cy, w, h)
        return [(cls, cx, cy, w, h)]
    if n == 8:
        xs, ys = nums[0::2], nums[1::2]
        cx, cy, w, h = aabb_from_points(xs, ys)
        return [(cls, cx, cy, w, h)]
    if n >= 6 and n % 2 == 0:
        xs, ys = nums[0::2], nums[1::2]
        cx, cy, w, h = aabb_from_points(xs, ys)
        return [(cls, cx, cy, w, h)]
    return []


def read_label_instances(label_path) -> list[tuple[int, float, float, float, float]]:
    from pathlib import Path

    p = Path(label_path)
    if not p.is_file():
        return []
    out: list[tuple[int, float, float, float, float]] = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        out.extend(parse_yolo_line_raw(parts))
    return out


def xyxy_pixel(
    cx: float, cy: float, w: float, h: float, iw: int, ih: int, pad: float = 0.08
) -> tuple[int, int, int, int]:
    """Normalized YOLO box -> pixel xyxy with optional relative padding."""
    pw, ph = w * (1.0 + pad), h * (1.0 + pad)
    px1 = (cx - pw / 2) * iw
    py1 = (cy - ph / 2) * ih
    px2 = (cx + pw / 2) * iw
    py2 = (cy + ph / 2) * ih
    x1 = max(0, min(iw - 1, int(px1)))
    y1 = max(0, min(ih - 1, int(py1)))
    x2 = max(0, min(iw, int(px2) + 1))
    y2 = max(0, min(ih, int(py2) + 1))
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = 0, 0, iw, ih
    return x1, y1, x2, y2
