"""Control verification, isolated from vision: command IK targets in sim and
measure the achieved TCP pose against the commanded pose.

Usage: MUJOCO_GL=egl python scripts/eval_ik.py
Writes results/ik_eval.json.
"""

import argparse
import json
import math
import os

import numpy as np

from vision_pick_place.config import load_config, repo_path
from vision_pick_place.control.ik import IKSolver, topdown_quat
from vision_pick_place.sim import PickPlaceSim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    n = args.n or cfg.eval.ik_targets
    rng = np.random.default_rng(cfg.seed)

    sim = PickPlaceSim(cfg)
    ik = cfg.ik
    solver = IKSolver(
        sim.model,
        damping=ik.damping,
        max_iters=ik.max_iters,
        tol_pos=ik.tol_pos,
        tol_ori=ik.tol_ori,
        step_max=ik.step_max,
        nullspace_gain=ik.nullspace_gain,
    )
    ws = cfg.workspace

    solved, reached_pos, reached_ori, conds, iters = 0, [], [], [], []
    import mujoco

    for _ in range(n):
        target_pos = np.array([rng.uniform(*ws.x), rng.uniform(*ws.y), rng.uniform(0.02, 0.25)])
        yaw = rng.uniform(0, math.pi)
        target_quat = topdown_quat(yaw)

        # arm alone; objects parked
        sim.reset("cube", (1.8, 0.4, 0.0), (0.45, 0.15), settle_steps=0)
        res = solver.solve(
            target_pos, target_quat, q_init=sim.arm_qpos, q_posture=sim.home_arm_qpos
        )
        conds.append(res.jac_cond)
        iters.append(res.iters)
        if not res.success:
            continue
        solved += 1

        # execute: interpolate to the IK solution, then hold
        q_from, q_to = sim.arm_qpos, res.qpos
        steps = max(int(np.abs(q_to - q_from).max() / (cfg.controller.joint_speed * sim.dt)), 1)
        for k in range(1, steps + 1):
            sim.set_arm_ctrl(q_from + (q_to - q_from) * (k / steps))
            sim.step()
        sim.step(200)

        achieved = sim.tcp_pos
        reached_pos.append(np.linalg.norm(achieved - target_pos) * 1000)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, sim.tcp_xmat.flatten())
        dq = np.empty(4)
        neg = np.empty(4)
        mujoco.mju_negQuat(neg, quat)
        mujoco.mju_mulQuat(dq, target_quat, neg)
        vel = np.empty(3)
        mujoco.mju_quat2Vel(vel, dq, 1.0)
        reached_ori.append(math.degrees(np.linalg.norm(vel)))

    sim.close()
    out = {
        "targets": n,
        "ik_convergence_rate": solved / n,
        "executed_pos_err_mm": {
            "mean": float(np.mean(reached_pos)),
            "median": float(np.median(reached_pos)),
            "p95": float(np.percentile(reached_pos, 95)),
            "max": float(np.max(reached_pos)),
        },
        "executed_ori_err_deg": {
            "mean": float(np.mean(reached_ori)),
            "p95": float(np.percentile(reached_ori, 95)),
        },
        "jac_cond": {"median": float(np.median(conds)), "max": float(np.max(conds))},
        "ik_iters": {"mean": float(np.mean(iters)), "max": int(np.max(iters))},
    }
    os.makedirs(repo_path("results"), exist_ok=True)
    with open(repo_path("results", "ik_eval.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
