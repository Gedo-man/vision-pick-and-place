"""Batch episode runners and result aggregation."""

from __future__ import annotations

import numpy as np

from p2a.control.pick_place import (
    FAILURE_MODES,
    EpisodeResult,
    PickPlaceController,
    run_episode,
)
from p2a.eval.metrics import summarize_rate
from p2a.sim import OBJECT_TYPES, PickPlaceSim


def sample_episode(rng: np.random.Generator, ws) -> tuple[tuple, tuple]:
    """Random object start (x, y, yaw) and target (x, y), min separation enforced."""
    while True:
        ox, oy = rng.uniform(*ws.x), rng.uniform(*ws.y)
        tx, ty = rng.uniform(*ws.x), rng.uniform(*ws.y)
        if np.hypot(ox - tx, oy - ty) >= ws.min_obj_target_dist:
            return (ox, oy, rng.uniform(-np.pi, np.pi)), (tx, ty)


def run_trials(
    sim: PickPlaceSim,
    controller: PickPlaceController,
    estimator,
    n_trials: int,
    tolerances: list,
    rng: np.random.Generator,
    ws,
    objects: tuple = OBJECT_TYPES,
    progress: bool = False,
) -> list[EpisodeResult]:
    results = []
    for i in range(n_trials):
        obj = objects[i % len(objects)]
        obj_xy_yaw, target_xy = sample_episode(rng, ws)
        r = run_episode(
            sim, controller, estimator, obj, obj_xy_yaw, target_xy, tolerances
        )
        results.append(r)
        if progress and (i + 1) % 10 == 0:
            done = sum(res.success[max(tolerances)] for res in results)
            print(f"  {i + 1}/{n_trials} trials, running success {done}/{i + 1}", flush=True)
    return results


def aggregate(results: list[EpisodeResult], tolerances: list) -> dict:
    n = len(results)
    out = {
        "trials": n,
        "success": {
            f"{tol:g}m": summarize_rate(sum(r.success[tol] for r in results), n)
            for tol in tolerances
        },
        "failure_modes": {
            m: sum(r.failure_mode == m for r in results) for m in FAILURE_MODES
        },
        "final_dist_mm": {
            "mean": float(np.mean([r.final_dist_m for r in results]) * 1000),
            "median": float(np.median([r.final_dist_m for r in results]) * 1000),
        },
        "est_pos_err_mm": {
            "mean": float(np.mean([r.est_pos_err_mm for r in results])),
            "p95": float(np.percentile([r.est_pos_err_mm for r in results], 95)),
        },
        "class_accuracy": float(np.mean([r.class_correct for r in results])),
        "max_jac_cond": float(np.max([r.max_jac_cond for r in results])),
    }
    # success rate per object type
    out["per_object"] = {}
    for obj in OBJECT_TYPES:
        subset = [r for r in results if r.object_type == obj]
        if subset:
            out["per_object"][obj] = {
                f"{tol:g}m": summarize_rate(
                    sum(r.success[tol] for r in subset), len(subset)
                )
                for tol in tolerances
            }
    return out
