"""ResNet18 backbone with pose-regression heads.

Choice rationale: an 11M-parameter ImageNet-pretrained backbone is the right
weight class for 8GB VRAM shared with a physics sim, and single-object pose
regression from a fixed calibrated camera does not need a detector. Heads:
  class_logits -- 3-way object type
  pos          -- workspace-normalized (x, y, z)
  yaw          -- (sin, cos), supervised only for yaw-identifiable objects
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class PoseNet(nn.Module):
    def __init__(self, n_classes: int = 3, pretrained: bool = False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.class_head = nn.Linear(512, n_classes)
        self.pos_head = nn.Linear(512, 3)
        self.yaw_head = nn.Linear(512, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(x)
        return {
            "class_logits": self.class_head(feat),
            "pos": self.pos_head(feat),
            "yaw": self.yaw_head(feat),
        }


def pose_loss(out, target, pos_weight: float, yaw_weight: float):
    """CE for class, SmoothL1 for position, masked SmoothL1 for yaw (sin, cos)."""
    ce = nn.functional.cross_entropy(out["class_logits"], target["class"])
    pos = nn.functional.smooth_l1_loss(out["pos"], target["pos"])
    yaw_err = nn.functional.smooth_l1_loss(
        out["yaw"], target["yaw"], reduction="none"
    ).mean(dim=1)
    mask = target["yaw_mask"]
    yaw = (yaw_err * mask).sum() / mask.sum().clamp(min=1.0)
    total = ce + pos_weight * pos + yaw_weight * yaw
    return total, {"ce": ce.item(), "pos": pos.item(), "yaw": yaw.item()}
