"""A small CNN for 28×28 doodles.

The first convolution is returned with the logits so the browser can show the
feature maps the network actually computes.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoodleCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(96)
        self.drop = nn.Dropout(p=0.1)
        self.fc = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = F.relu(self.bn1(self.conv1(x)))
        hidden = F.max_pool2d(features, 2)
        hidden = F.max_pool2d(F.relu(self.bn2(self.conv2(hidden))), 2)
        hidden = F.max_pool2d(F.relu(self.bn3(self.conv3(hidden))), 2)
        hidden = F.relu(self.bn4(self.conv4(hidden)))
        pooled = F.adaptive_avg_pool2d(hidden, 1).flatten(1)
        logits = self.fc(self.drop(pooled))
        return logits, features


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
