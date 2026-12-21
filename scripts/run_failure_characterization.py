"""Failure-mode characterization beyond the flat noise ablation.

Three studies:
  1. object x noise grid   -- which geometries fail under which noise regimes,
                              with failure-type breakdown (grasp_miss / drop /
                              place_miss / ik_failure)
  2. IK conditioning map   -- polar sweep of top-down reach targets: solver
                              convergence, Jacobian condition number, and
                              manipulability vs distance from the base
  3. workspace-zone stress -- pick-and-place success in radial zones out to the
                              arm's reach limit. Uses ground-truth pose input:
                              the vision model was trained only on the nominal
                              workspace, so learned estimates outside it would
                              conflate perception OOD error with arm-geometry
                              effects. This isolates the arm/configuration axis.

Usage: MUJOCO_GL=egl python scripts/run_failure_characterization.py
Writes results/failure_characterization.json.
"""

import argparse
import json
import math
import os
import time

import numpy as np

from vision_pick_place.config import load_config, repo_path
from vision_pick_place.control.ik import IKSolver, topdown_quat
from vision_pick_place.control.pick_place import (
    PickPlaceController,
    run_episode,
)
from vision_pick_place.eval import aggregate
from vision_pick_place.sim import OBJECT_TYPES, PickPlaceSim
from vision_pick_place.vision.estimator import GroundTruthEstimator, NoisyEstimator

ZONES = {
    "near": (0.28, 0.38),
    "nominal": (0.42, 0.58),
    "far": (0.60, 0.70),
    "extreme": (0.70, 0.78),
}
ZONE_ANGLE = 0.65  # rad, +/- around the +x axis


def object_noise_grid(cfg, sim, controller, tols):
    n = cfg.eval.failure_grid_trials_per_cell
    grid = {}
    for oi, obj in enumerate(OBJECT_TYPES):
        grid[obj] = {}
        for li, (level, (pos_sigma, yaw_sigma)) in enumerate(vars(cfg.eval.noise_levels).items()):
            rng = np.random.default_rng(cfg.seed * 10000 + oi * 100 + li)
            estimator = NoisyEstimator(pos_sigma, yaw_sigma, rng)
            results = []
            for _ in range(n):
                from vision_pick_place.eval.episodes import sample_episode

                obj_xy_yaw, target_xy = sample_episode(rng, cfg.workspace)
                results.append(
                    run_episode(sim, controller, estimator, obj, obj_xy_yaw, target_xy, tols)
                )
            cell = aggregate(results, tols)
            grid[obj][level] = {
                "success": cell["success"],
                "failure_modes": cell["failure_modes"],
                "final_dist_mm_median": cell["final_dist_mm"]["median"],
            }
            print(
                f"  grid {obj}/{level}: {cell['success'][f'{max(tols):g}m']['successes']}/{n}",
                flush=True,
            )
    return grid


def ik_conditioning_map(cfg, sim):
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
    radii = np.arange(0.25, 0.86, 0.025)
    angles = np.linspace(-ZONE_ANGLE, ZONE_ANGLE, 5)
    rows = []
    for r in radii:
        for th in angles:
            for z, kind in ((0.025, "grasp"), (0.18, "hover")):
                pos = np.array([r * math.cos(th), r * math.sin(th), z])
                res = solver.solve(
                    pos,
                    topdown_quat(math.pi / 2),
                    q_init=sim.home_arm_qpos,
                    q_posture=sim.home_arm_qpos,
                )
                rows.append(
                    {
                        "r": round(float(r), 3),
                        "theta": round(float(th), 3),
                        "z": z,
                        "kind": kind,
                        "solved": res.success,
                        "pos_err_mm": round(res.pos_err * 1000, 2),
                        "jac_cond": round(res.jac_cond, 1),
                        "manipulability": float(f"{res.manipulability:.3e}"),
                    }
                )
    # per-radius summary at grasp height
    by_radius = {}
    for r in radii:
        sub = [x for x in rows if x["r"] == round(float(r), 3) and x["kind"] == "grasp"]
        by_radius[f"{r:.3f}"] = {
            "solve_rate": sum(x["solved"] for x in sub) / len(sub),
            "median_jac_cond": float(np.median([x["jac_cond"] for x in sub])),
            "median_manipulability": float(np.median([x["manipulability"] for x in sub])),
        }
    return {"samples": rows, "by_radius_grasp": by_radius}


def zone_stress(cfg, sim, controller, tols):
    n = cfg.eval.stress_trials_per_zone
    estimator = GroundTruthEstimator()
    zones = {}
    for zi, (zone, (r_lo, r_hi)) in enumerate(ZONES.items()):
        rng = np.random.default_rng(cfg.seed * 100000 + zi)
        results = []
        for _ in range(n):
            while True:
                r1, th1 = rng.uniform(r_lo, r_hi), rng.uniform(-ZONE_ANGLE, ZONE_ANGLE)
                r2, th2 = rng.uniform(r_lo, r_hi), rng.uniform(-ZONE_ANGLE, ZONE_ANGLE)
                ox, oy = r1 * math.cos(th1), r1 * math.sin(th1)
                tx, ty = r2 * math.cos(th2), r2 * math.sin(th2)
                if math.hypot(ox - tx, oy - ty) >= cfg.workspace.min_obj_target_dist:
                    break
            obj = OBJECT_TYPES[len(results) % len(OBJECT_TYPES)]
            results.append(
                run_episode(
                    sim,
                    controller,
                    estimator,
                    obj,
                    (ox, oy, rng.uniform(-math.pi, math.pi)),
                    (tx, ty),
                    tols,
                )
            )
        agg = aggregate(results, tols)
        zones[zone] = {
            "radius_range_m": [r_lo, r_hi],
            "success": agg["success"],
            "failure_modes": agg["failure_modes"],
            "max_jac_cond": agg["max_jac_cond"],
        }
        print(
            f"  zone {zone} ({r_lo}-{r_hi}m): "
            f"{agg['success'][f'{max(tols):g}m']['successes']}/{n} "
            f"max_cond={agg['max_jac_cond']:.0f}",
            flush=True,
        )
    return zones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    tols = list(cfg.eval.success_tolerances)

    sim = PickPlaceSim(cfg)
    controller = PickPlaceController(sim, cfg)

    t0 = time.time()
    print("1/3 object x noise grid", flush=True)
    grid = object_noise_grid(cfg, sim, controller, tols)
    print("2/3 IK conditioning map", flush=True)
    ik_map = ik_conditioning_map(cfg, sim)
    print("3/3 workspace-zone stress (ground-truth pose input)", flush=True)
    zones = zone_stress(cfg, sim, controller, tols)
    sim.close()

    out = {
        "object_noise_grid": grid,
        "ik_conditioning": ik_map,
        "workspace_zones": zones,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(repo_path("results"), exist_ok=True)
    with open(repo_path("results", "failure_characterization.json"), "w") as f:
        json.dump(out, f, indent=2)
    # console summary without the raw IK samples
    brief = {k: v for k, v in out.items() if k != "ik_conditioning"}
    brief["ik_conditioning_by_radius"] = ik_map["by_radius_grasp"]
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
