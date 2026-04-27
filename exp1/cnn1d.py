"""1D-CNN used by Exp1 training and Exp3 geophone inference."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, n_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return self.head(z)


def load_exp1_cnn(
    weights_path: Path,
    *,
    n_classes: int = 4,
    dropout: float = 0.3,
    device: str | torch.device = "cpu",
) -> tuple[CNN1D, list[str]]:
    device = torch.device(device)
    try:
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(weights_path, map_location=device)
    classes = list(ckpt.get("classes", []))
    if classes:
        n_classes = len(classes)
    else:
        head_w = ckpt["model"].get("head.3.weight")
        if head_w is not None:
            n_classes = int(head_w.shape[0])
    model = CNN1D(n_classes=n_classes, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, classes
