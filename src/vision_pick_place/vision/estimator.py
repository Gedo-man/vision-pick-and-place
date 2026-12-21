"""Pose estimator interface consumed by the controller.

Three implementations with the same contract:
  GroundTruthEstimator -- reads simulator state (isolates control from vision)
  NoisyEstimator       -- ground truth + calibrated Gaussian noise (ablations)
  LearnedEstimator     -- renders the observation camera and runs the CNN
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vision_pick_place.sim import PickPlaceSim


@dataclass
class PoseEstimate:
    pos: np.ndarray  # (3,) world frame, m
    yaw: float  # rad; only meaningful for objects with identifiable yaw
    obj_class: str  # "cube" | "cylinder" | "sphere"
    class_probs: np.ndarray | None = None


class GroundTruthEstimator:
    name = "ground_truth"

    def estimate(self, sim: PickPlaceSim) -> PoseEstimate:
        pos, yaw = sim.gt_object_pose()
        return PoseEstimate(pos=pos, yaw=yaw, obj_class=sim.active_object)


class NoisyEstimator:
    """Ground truth corrupted with i.i.d. Gaussian noise (position + yaw)."""

    def __init__(self, pos_sigma_m: float, yaw_sigma_deg: float, rng: np.random.Generator):
        self.pos_sigma = pos_sigma_m
        self.yaw_sigma = math.radians(yaw_sigma_deg)
        self.rng = rng
        self.name = f"noisy(pos={pos_sigma_m * 1000:.0f}mm,yaw={yaw_sigma_deg:.0f}deg)"

    def estimate(self, sim: PickPlaceSim) -> PoseEstimate:
        pos, yaw = sim.gt_object_pose()
        pos = pos + self.rng.normal(0.0, self.pos_sigma, 3)
        yaw = yaw + self.rng.normal(0.0, self.yaw_sigma)
        return PoseEstimate(pos=pos, yaw=yaw, obj_class=sim.active_object)


class LearnedEstimator:
    """CNN pose estimation from the fixed observation camera."""

    name = "learned"

    def __init__(self, checkpoint: str, cfg, device: str | None = None):
        import torch

        from vision_pick_place.vision.model import PoseNet

        self.cfg = cfg
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.net = PoseNet()
        self.net.load_state_dict(ckpt["model"])
        self.net.to(self.device).eval()
        self.classes = ckpt["classes"]
        self.pos_center = np.asarray(ckpt["pos_center"])
        self.pos_scale = np.asarray(ckpt["pos_scale"])

    def estimate(self, sim: PickPlaceSim) -> PoseEstimate:
        from vision_pick_place.vision.dataset import IMAGENET_MEAN, IMAGENET_STD, resize_image

        img = sim.render(camera=self.cfg.sim.obs_camera, size=self.cfg.sim.render_size)
        img = resize_image(img, self.cfg.sim.image_size)
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = self.torch.from_numpy(x.transpose(2, 0, 1))[None].to(self.device)
        with self.torch.no_grad():
            out = self.net(x)
        probs = out["class_logits"].softmax(-1)[0].cpu().numpy()
        pos = out["pos"][0].cpu().numpy() * self.pos_scale + self.pos_center
        sin_yaw, cos_yaw = out["yaw"][0].cpu().numpy()
        return PoseEstimate(
            pos=pos,
            yaw=math.atan2(sin_yaw, cos_yaw),
            obj_class=self.classes[int(probs.argmax())],
            class_probs=probs,
        )
