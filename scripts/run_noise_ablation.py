"""Robustness ablation: pipeline success rate vs injected vision noise.

Uses ground-truth pose + calibrated Gaussian noise so the noise level is exact
and controlled (the learned estimator's own error is characterized separately
in eval_vision.py / run_e2e.py).

Usage: MUJOCO_GL=egl python scripts/run_noise_ablation.py
Writes results/noise_ablation.json.
"""

import argparse
import json
import os
import time

import numpy as np

from vision_pick_place.config import load_config, repo_path
from vision_pick_place.control.pick_place import PickPlaceController
from vision_pick_place.eval import aggregate, run_trials
from vision_pick_place.sim import PickPlaceSim
from vision_pick_place.vision.estimator import NoisyEstimator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--trials", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    n = args.trials or cfg.eval.ablation_trials_per_level
    tols = list(cfg.eval.success_tolerances)

    sim = PickPlaceSim(cfg)
    controller = PickPlaceController(sim, cfg)

    out = {"trials_per_level": n, "levels": {}}
    for idx, (level, (pos_sigma, yaw_sigma)) in enumerate(vars(cfg.eval.noise_levels).items()):
        rng = np.random.default_rng(cfg.seed * 1000 + idx)
        estimator = NoisyEstimator(pos_sigma, yaw_sigma, rng)
        t0 = time.time()
        print(
            f"[{level}] pos_sigma={pos_sigma * 1000:.0f}mm yaw_sigma={yaw_sigma:.0f}deg", flush=True
        )
        results = run_trials(sim, controller, estimator, n, tols, rng, cfg.workspace, progress=True)
        summary = aggregate(results, tols)
        summary["pos_sigma_mm"] = pos_sigma * 1000
        summary["yaw_sigma_deg"] = yaw_sigma
        summary["elapsed_s"] = round(time.time() - t0, 1)
        out["levels"][level] = summary
    sim.close()

    os.makedirs(repo_path("results"), exist_ok=True)
    with open(repo_path("results", "noise_ablation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
