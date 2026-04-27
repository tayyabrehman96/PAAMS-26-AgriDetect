"""Small ImageNet-pretrained backbone for crop classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=w)
    in_f = m.fc.in_features
    m.fc = nn.Linear(in_f, num_classes)
    return m
