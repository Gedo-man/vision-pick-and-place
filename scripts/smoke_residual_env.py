"""Smoke-test PickPlaceResidualEnv: reset + one random residual step.

Usage:
  MUJOCO_GL=egl python scripts/smoke_residual_env.py
  MUJOCO_GL=egl python scripts/smoke_residual_env.py --noise medium
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

from vision_pick_place.config import load_config
from vision_pick_place.control.residual_env import PickPlaceResidualEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--noise",
        default="clean",
        choices=["clean", "low", "medium", "high"],
        help="Noise level from configs/default.yaml eval.noise_levels",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    level = getattr(cfg.eval.noise_levels, args.noise)
    noise = (float(level[0]), float(level[1]))

    env = PickPlaceResidualEnv(cfg=cfg, noise=noise)
    obs, info = env.reset(seed=args.seed)
    print(f"reset obs shape={obs.shape} dtype={obs.dtype}")
    print(f"reset info object={info['object_type']} estimator={info['estimator']}")
    print(f"obs[:4] (est pos+yaw)={obs[:4]}")

    action = env.action_space.sample()
    obs2, reward, terminated, truncated, step_info = env.step(action)
    print(f"action residual={action}")
    print(f"step reward={reward:.3f} terminated={terminated} truncated={truncated}")
    print(
        f"lift={step_info['lift_success']} place={step_info['place_success']} "
        f"failure={step_info['failure_mode']} phase={step_info['phase_reached']}"
    )
    print(f"terminal obs shape={obs2.shape}")
    env.close()
    print("smoke_residual_env: ok")


if __name__ == "__main__":
    main()
