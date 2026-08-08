"""Synthetic pose dataset: renders from the fixed observation camera + labels.

Labels are the *settled* ground-truth poses read back from the simulator after
the object comes to rest, not the sampled placement values.
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from p2a.config import repo_path
from p2a.sim import OBJECT_TYPES, PickPlaceSim

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASSES = tuple(OBJECT_TYPES)


def resize_image(img: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))


def pos_normalization(cfg) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis center/scale mapping workspace positions roughly to [-1, 1]."""
    ws = cfg.workspace
    center = np.array([(ws.x[0] + ws.x[1]) / 2, (ws.y[0] + ws.y[1]) / 2, 0.0325])
    scale = np.array([(ws.x[1] - ws.x[0]) / 2, (ws.y[1] - ws.y[0]) / 2, 0.0325])
    return center, scale


def sample_placement(rng: np.random.Generator, ws, margin: float = 0.0):
    return (
        rng.uniform(ws.x[0] + margin, ws.x[1] - margin),
        rng.uniform(ws.y[0] + margin, ws.y[1] - margin),
        rng.uniform(-np.pi, np.pi),
    )


def generate(cfg, n_images: int | None = None, seed: int | None = None) -> str:
    """Render the dataset to cfg.dataset.root; returns the root path."""
    root = repo_path(cfg.dataset.root)
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)

    n = n_images or cfg.dataset.n_images
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    sim = PickPlaceSim(cfg)

    # deterministic split assignment
    splits = vars(cfg.dataset.splits)
    order = rng.permutation(n)
    split_of = np.empty(n, dtype=object)
    lo = 0
    for name, frac in splits.items():
        hi = n if name == list(splits)[-1] else lo + int(round(frac * n))
        split_of[order[lo:hi]] = name
        lo = hi

    records = []
    for i in range(n):
        obj = CLASSES[i % len(CLASSES)]
        x, y, yaw = sample_placement(rng, cfg.workspace)
        tx, ty = sample_placement(rng, cfg.workspace)[:2]
        sim.reset(obj, (x, y, yaw), (tx, ty), settle_steps=60)
        sim.randomize_visuals(rng)
        img = sim.render(size=cfg.sim.render_size)
        img = resize_image(img, cfg.sim.image_size)
        fname = f"{i:06d}.png"
        Image.fromarray(img).save(os.path.join(img_dir, fname))

        pos, gt_yaw = sim.gt_object_pose()
        records.append(
            {
                "image": fname,
                "class": obj,
                "pos": [float(v) for v in pos],
                "yaw": float(gt_yaw),
                "split": str(split_of[i]),
            }
        )
    sim.reset_visuals()
    sim.close()

    center, scale = pos_normalization(cfg)
    meta = {
        "classes": list(CLASSES),
        "pos_center": center.tolist(),
        "pos_scale": scale.tolist(),
        "render_size": cfg.sim.render_size,
        "image_size": cfg.sim.image_size,
        "n_images": n,
    }
    with open(os.path.join(root, "labels.json"), "w") as f:
        json.dump({"meta": meta, "records": records}, f)
    return root


class PoseDataset:
    """Torch-style dataset over the generated renders."""

    def __init__(self, root: str, split: str, augment: bool = False):
        import torch  # local: keep module importable without torch
        from torchvision import transforms

        self.torch = torch
        with open(os.path.join(root, "labels.json")) as f:
            payload = json.load(f)
        self.meta = payload["meta"]
        self.records = [r for r in payload["records"] if r["split"] == split]
        assert self.records, f"no records for split {split!r}"
        self.img_dir = os.path.join(root, "images")
        self.center = np.array(self.meta["pos_center"], dtype=np.float32)
        self.scale = np.array(self.meta["pos_scale"], dtype=np.float32)
        self.class_idx = {c: i for i, c in enumerate(self.meta["classes"])}

        norm = transforms.Normalize(IMAGENET_MEAN.tolist(), IMAGENET_STD.tolist())
        if augment:
            self.tf = transforms.Compose(
                [
                    transforms.ColorJitter(0.35, 0.35, 0.35, 0.03),
                    transforms.ToTensor(),
                    norm,
                ]
            )
        else:
            self.tf = transforms.Compose([transforms.ToTensor(), norm])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = Image.open(os.path.join(self.img_dir, r["image"])).convert("RGB")
        x = self.tf(img)
        pos = (np.array(r["pos"], dtype=np.float32) - self.center) / self.scale
        yaw = float(r["yaw"])
        target = {
            "class": self.class_idx[r["class"]],
            "pos": self.torch.from_numpy(pos),
            "yaw": self.torch.tensor(
                [np.sin(yaw), np.cos(yaw)], dtype=self.torch.float32
            ),
            # yaw supervision only where yaw is identifiable (cube has the marker tab)
            "yaw_mask": self.torch.tensor(
                1.0 if r["class"] == "cube" else 0.0, dtype=self.torch.float32
            ),
        }
        return x, target
