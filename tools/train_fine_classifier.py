#!/usr/bin/env python3
"""Train ResNet18 on folders from build_fine_crop_dataset.py (ImageFolder layout)."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.datasets.folder import default_loader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fine_species.classifier_model import build_resnet18  # noqa: E402
from fine_species.inference import save_checkpoint, save_class_index  # noqa: E402


class FileListDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, y = self.samples[i]
        img = default_loader(path)
        return self.transform(img), y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="e.g. data/fine_crops (must contain train/ subfolders)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "fine_classifier")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--val-split", type=float, default=0.12, help="If no valid/ split, hold out this fraction of train")
    ap.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Cap images per class (0 = all). Use e.g. 400 for faster CPU runs; full quality uses 0.",
    )
    args = ap.parse_args()

    data_root = args.data.resolve()
    train_dir = data_root / "train"
    val_dir = data_root / "valid"
    if not train_dir.is_dir():
        raise SystemExit(f"Need {train_dir} with one subfolder per class")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = args.img_size

    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(0.12, 0.12, 0.08, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    scan = datasets.ImageFolder(train_dir, transform=None)
    classes = scan.classes
    n_classes = len(classes)
    if n_classes < 2:
        raise SystemExit("Need at least 2 classes under train/")
    samples = scan.samples
    if args.max_per_class and args.max_per_class > 0:
        by_c: dict[int, list[tuple[str, int]]] = {c: [] for c in range(n_classes)}
        for p, y in samples:
            by_c[y].append((p, y))
        rng_mc = random.Random(42)
        capped: list[tuple[str, int]] = []
        cap = args.max_per_class
        for c in range(n_classes):
            rows = by_c[c]
            rng_mc.shuffle(rows)
            capped.extend(rows[:cap])
        rng_mc.shuffle(capped)
        samples = capped
        print(f"Using max {cap} images/class -> {len(samples)} training files total.", flush=True)

    use_holdout = True
    if val_dir.is_dir() and any(val_dir.iterdir()):
        val_scan = datasets.ImageFolder(val_dir, transform=None)
        if val_scan.classes == classes:
            train_ds = FileListDataset(samples, train_tf)
            val_ds = FileListDataset(val_scan.samples, val_tf)
            use_holdout = False
        else:
            print(
                "Note: valid/ is missing some train/ classes (common for merged YOLO splits). "
                f"train classes={len(classes)}, valid classes={len(val_scan.classes)} - "
                "using random holdout from train only.",
                flush=True,
            )

    if use_holdout:
        rng = random.Random(42)
        idx = list(range(len(samples)))
        rng.shuffle(idx)
        n_val = max(1, int(len(samples) * args.val_split))
        if len(samples) - n_val < 1:
            raise SystemExit("Not enough training images for val split")
        val_ix = set(idx[:n_val])
        train_samples = [samples[i] for i in idx if i not in val_ix]
        val_samples = [samples[i] for i in idx if i in val_ix]
        train_ds = FileListDataset(train_samples, train_tf)
        val_ds = FileListDataset(val_samples, val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = build_resnet18(n_classes, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.CrossEntropyLoss()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_class_index(out_dir, classes)

    best_acc = 0.0
    best_path = out_dir / "best.pt"

    for epoch in range(args.epochs):
        model.train()
        loss_tr = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch+1}/{args.epochs} train", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_tr += loss.item() * x.size(0)
        sched.step()
        loss_tr /= len(train_loader.dataset)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        acc = correct / max(1, total)
        print(f"epoch {epoch+1}: train_loss={loss_tr:.4f} val_acc={acc:.4f}")
        if acc >= best_acc:
            best_acc = acc
            save_checkpoint(best_path, model, classes, img_size)

    print("Saved", best_path, "best val acc", best_acc)


if __name__ == "__main__":
    main()
