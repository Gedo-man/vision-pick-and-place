"""Render a pick-and-place episode to an mp4 (and a filmstrip png).

Usage: MUJOCO_GL=egl python scripts/render_demo.py [--object cube] [--estimator gt|learned]

The default, gt, uses the simulator's true object pose and needs no trained network.
Use --estimator learned to run the full camera pipeline.
"""

import argparse
import os

import imageio
import numpy as np

from vision_pick_place.config import load_config, repo_path
from vision_pick_place.control.pick_place import PickPlaceController, run_episode
from vision_pick_place.sim import PickPlaceSim
from vision_pick_place.vision.estimator import GroundTruthEstimator, LearnedEstimator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="cube", choices=["cube", "cylinder", "sphere"])
    ap.add_argument("--estimator", default="gt", choices=["gt", "learned"])
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config()
    sim = PickPlaceSim(cfg)
    controller = PickPlaceController(sim, cfg)
    if args.estimator == "gt":
        estimator = GroundTruthEstimator()
    else:
        estimator = LearnedEstimator(repo_path(cfg.train.checkpoint), cfg)

    rng = np.random.default_rng(args.seed)
    ws = cfg.workspace
    obj_xy_yaw = (
        rng.uniform(*ws.x),
        rng.uniform(*ws.y),
        rng.uniform(-np.pi, np.pi),
    )
    target_xy = (rng.uniform(*ws.x), rng.uniform(*ws.y))

    frames = []
    counter = {"n": 0}

    def hook(s):
        counter["n"] += 1
        if counter["n"] % 20 == 0:  # dt=0.002 -> 25 fps
            frames.append(s.render(camera=cfg.sim.demo_camera, size=448))

    sim.step_hook = hook
    result = run_episode(
        sim,
        controller,
        estimator,
        args.object,
        obj_xy_yaw,
        target_xy,
        list(cfg.eval.success_tolerances),
    )
    sim.step_hook = None
    print(
        f"{args.object}: success={result.success} dist={result.final_dist_m * 1000:.1f}mm "
        f"mode={result.failure_mode} frames={len(frames)}"
    )

    out = repo_path(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # faststart puts moov before mdat so IDE/browser previews can open the file.
    imageio.mimwrite(
        f"{out}_{args.object}.mp4",
        frames,
        fps=25,
        codec="libx264",
        pixelformat="yuv420p",
        output_params=["-movflags", "+faststart"],
    )
    strip = np.hstack([frames[i] for i in np.linspace(0, len(frames) - 1, 6, dtype=int)])
    imageio.imwrite(f"{out}_{args.object}_strip.png", strip)
    print(f"wrote {out}_{args.object}.mp4 and filmstrip")
    sim.close()


if __name__ == "__main__":
    main()
