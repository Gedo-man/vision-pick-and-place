"""Training loop for the pose network (AMP, cosine LR, best-by-val-pos-error)."""

from __future__ import annotations

import math
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from vision_pick_place.config import repo_path
from vision_pick_place.vision.dataset import PoseDataset
from vision_pick_place.vision.model import PoseNet, pose_loss


def _collate_device(batch_target, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch_target.items()}


@torch.no_grad()
def evaluate(net, loader, device, center, scale):
    """Mean position error (mm), cube yaw error (deg), class accuracy."""
    net.eval()
    pos_errs, yaw_errs, correct, total = [], [], 0, 0
    for x, t in loader:
        x = x.to(device)
        out = net(x)
        pred_pos = out["pos"].cpu().numpy() * scale + center
        true_pos = t["pos"].numpy() * scale + center
        pos_errs.extend(np.linalg.norm(pred_pos - true_pos, axis=1))
        pred_cls = out["class_logits"].argmax(1).cpu()
        correct += (pred_cls == t["class"]).sum().item()
        total += len(x)
        mask = t["yaw_mask"].numpy() > 0.5
        if mask.any():
            py = out["yaw"].cpu().numpy()[mask]
            ty = t["yaw"].numpy()[mask]
            pred_yaw = np.arctan2(py[:, 0], py[:, 1])
            true_yaw = np.arctan2(ty[:, 0], ty[:, 1])
            d = (pred_yaw - true_yaw + np.pi) % (2 * np.pi) - np.pi
            yaw_errs.extend(np.degrees(np.abs(d)))
    return {
        "pos_err_mm": float(np.mean(pos_errs) * 1000),
        "yaw_err_deg": float(np.mean(yaw_errs)) if yaw_errs else math.nan,
        "class_acc": correct / total,
    }


def train(cfg, quiet: bool = False) -> str:
    tc = cfg.train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = repo_path(cfg.dataset.root)

    train_ds = PoseDataset(root, "train", augment=True)
    val_ds = PoseDataset(root, "val")
    center, scale = train_ds.center, train_ds.scale
    train_dl = DataLoader(
        train_ds,
        batch_size=tc.batch_size,
        shuffle=True,
        num_workers=tc.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_dl = DataLoader(
        val_ds, batch_size=tc.batch_size, num_workers=tc.num_workers, pin_memory=True
    )

    net = PoseNet(pretrained=True).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc.epochs)
    scaler = torch.amp.GradScaler(device)

    ckpt_path = repo_path(tc.checkpoint)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    best = math.inf
    for epoch in range(tc.epochs):
        net.train()
        losses = []
        for x, t in train_dl:
            x = x.to(device, non_blocking=True)
            t = _collate_device(t, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device):
                out = net(x)
                loss, parts = pose_loss(out, t, tc.pos_loss_weight, tc.yaw_loss_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()

        metrics = evaluate(net, val_dl, device, center, scale)
        if not quiet:
            print(
                f"epoch {epoch + 1:02d}/{tc.epochs} loss={np.mean(losses):.4f} "
                f"val: pos={metrics['pos_err_mm']:.1f}mm "
                f"yaw={metrics['yaw_err_deg']:.1f}deg acc={metrics['class_acc']:.3f}",
                flush=True,
            )
        if metrics["pos_err_mm"] < best:
            best = metrics["pos_err_mm"]
            torch.save(
                {
                    "model": net.state_dict(),
                    "classes": train_ds.meta["classes"],
                    "pos_center": center.tolist(),
                    "pos_scale": scale.tolist(),
                    "val_metrics": metrics,
                    "epoch": epoch + 1,
                },
                ckpt_path,
            )
    if not quiet:
        print(f"best val pos error: {best:.1f}mm -> {ckpt_path}")
    return ckpt_path
