"""Load trained fine classifier; run on PIL crops."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from fine_species.classifier_model import build_resnet18
from fine_species.yolo_parse import xyxy_pixel


def pil_crop_xyxyn(pil: Image.Image, xyxyn: list[float], pad: float = 0.08) -> Image.Image:
    """Normalized xyxy (0..1) -> padded square-ish crop."""
    iw, ih = pil.size
    x1, y1, x2, y2 = map(float, xyxyn[:4])
    w, h = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    px1, py1, px2, py2 = xyxy_pixel(cx, cy, w, h, iw, ih, pad=pad)
    return pil.crop((px1, py1, px2, py2))


def default_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class FineSpeciesClassifier:
    def __init__(self, ckpt_path: Path | str, device: torch.device | None = None):
        ckpt_path = Path(ckpt_path)
        payload = torch.load(str(ckpt_path), map_location="cpu")
        self.classes: list[str] = list(payload["classes"])
        self.img_size = int(payload.get("img_size", 224))
        self.model = build_resnet18(len(self.classes), pretrained=False)
        self.model.load_state_dict(payload["model"])
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self._tfm = default_transform(self.img_size)

    @torch.inference_mode()
    def predict_pil(self, pil: Image.Image) -> tuple[str, float, list[float]]:
        x = self._tfm(pil.convert("RGB")).unsqueeze(0).to(self.device)
        logits = self.model(x)
        prob = F.softmax(logits, dim=1)[0]
        idx = int(prob.argmax().item())
        return self.classes[idx], float(prob[idx].item()), prob.cpu().tolist()


def load_classifier(path: Path | str | None, device: torch.device | None = None) -> FineSpeciesClassifier | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return FineSpeciesClassifier(p, device=device)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    classes: list[str],
    img_size: int,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "classes": classes,
            "img_size": img_size,
        },
        path,
    )


def save_class_index(out_dir: Path, classes: list[str]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = {c: i for i, c in enumerate(classes)}
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    (out_dir / "class_to_idx.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
