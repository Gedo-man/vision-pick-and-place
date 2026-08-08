"""Vision verification: pose error on the held-out test split (never seen in
training), reported per object class.

Usage: python scripts/eval_vision.py
Writes results/vision_eval.json.
"""

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from p2a.config import load_config, repo_path
from p2a.vision.dataset import PoseDataset
from p2a.vision.model import PoseNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = load_config(args.config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(
        repo_path(cfg.train.checkpoint), map_location=device, weights_only=True
    )
    net = PoseNet()
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()

    ds = PoseDataset(repo_path(cfg.dataset.root), args.split)
    dl = DataLoader(ds, batch_size=128, num_workers=2)
    center, scale = ds.center, ds.scale
    classes = ds.meta["classes"]

    rows = []
    with torch.no_grad():
        for x, t in dl:
            out = net(x.to(device))
            pred_pos = out["pos"].cpu().numpy() * scale + center
            true_pos = t["pos"].numpy() * scale + center
            pred_cls = out["class_logits"].argmax(1).cpu().numpy()
            py = out["yaw"].cpu().numpy()
            ty = t["yaw"].numpy()
            for j in range(len(x)):
                pred_yaw = np.arctan2(py[j, 0], py[j, 1])
                true_yaw = np.arctan2(ty[j, 0], ty[j, 1])
                yaw_err = np.degrees(
                    abs((pred_yaw - true_yaw + np.pi) % (2 * np.pi) - np.pi)
                )
                rows.append(
                    {
                        "class": classes[int(t["class"][j])],
                        "pred_class": classes[int(pred_cls[j])],
                        "pos_err_mm": float(
                            np.linalg.norm(pred_pos[j] - true_pos[j]) * 1000
                        ),
                        "xy_err_mm": float(
                            np.linalg.norm(pred_pos[j][:2] - true_pos[j][:2]) * 1000
                        ),
                        "yaw_err_deg": float(yaw_err),
                        "has_yaw": bool(t["yaw_mask"][j] > 0.5),
                    }
                )

    def stats(vals):
        return {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "p95": float(np.percentile(vals, 95)),
            "max": float(np.max(vals)),
        }

    out = {"split": args.split, "n": len(rows), "per_class": {}}
    for c in classes:
        sub = [r for r in rows if r["class"] == c]
        entry = {
            "n": len(sub),
            "class_accuracy": float(
                np.mean([r["pred_class"] == r["class"] for r in sub])
            ),
            "pos_err_mm": stats([r["pos_err_mm"] for r in sub]),
            "xy_err_mm": stats([r["xy_err_mm"] for r in sub]),
        }
        if sub and sub[0]["has_yaw"]:
            entry["yaw_err_deg"] = stats([r["yaw_err_deg"] for r in sub])
        out["per_class"][c] = entry
    out["overall"] = {
        "class_accuracy": float(np.mean([r["pred_class"] == r["class"] for r in rows])),
        "pos_err_mm": stats([r["pos_err_mm"] for r in rows]),
        "xy_err_mm": stats([r["xy_err_mm"] for r in rows]),
    }

    os.makedirs(repo_path("results"), exist_ok=True)
    with open(repo_path("results", "vision_eval.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
