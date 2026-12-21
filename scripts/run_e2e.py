"""End-to-end verification: vision-driven pick-and-place over randomized trials.

Usage: MUJOCO_GL=egl python scripts/run_e2e.py [--trials 100] [--estimator learned|gt]
Writes results/e2e.json and per-episode records to results/e2e_episodes.jsonl.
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
from vision_pick_place.vision.estimator import GroundTruthEstimator, LearnedEstimator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--estimator", default="learned", choices=["learned", "gt"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    n = args.trials or cfg.eval.e2e_trials
    seed = cfg.seed if args.seed is None else args.seed
    tols = list(cfg.eval.success_tolerances)

    sim = PickPlaceSim(cfg)
    controller = PickPlaceController(sim, cfg)
    if args.estimator == "learned":
        estimator = LearnedEstimator(repo_path(cfg.train.checkpoint), cfg)
    else:
        estimator = GroundTruthEstimator()

    rng = np.random.default_rng(seed)
    t0 = time.time()
    print(f"running {n} end-to-end trials with estimator={estimator.name}", flush=True)
    results = run_trials(sim, controller, estimator, n, tols, rng, cfg.workspace, progress=True)
    elapsed = time.time() - t0
    sim.close()

    summary = aggregate(results, tols)
    summary["estimator"] = estimator.name
    summary["seed"] = seed
    summary["elapsed_s"] = round(elapsed, 1)

    os.makedirs(repo_path("results"), exist_ok=True)
    with open(repo_path("results", "e2e.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(repo_path("results", "e2e_episodes.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r.to_dict()) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
