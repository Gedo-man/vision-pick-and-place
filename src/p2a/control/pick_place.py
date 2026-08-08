"""Scripted pick-and-place: waypoint state machine driven by a pose estimate.

The controller never reads the object's ground-truth pose -- it acts only on
the PoseEstimate it is given (grasp height comes from the *predicted* class).
Ground truth is used exclusively for outcome measurement and failure
classification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from p2a.control.ik import IKSolver, topdown_quat
from p2a.sim import PickPlaceSim
from p2a.vision.estimator import PoseEstimate

FAILURE_MODES = ("none", "ik_failure", "grasp_miss", "drop", "place_miss")

PHASES = (
    "pre_grasp",
    "descend",
    "close",
    "lift",
    "transfer",
    "lower",
    "open",
    "retreat",
)


def wrap_grasp_yaw(yaw: float) -> float:
    """Map a grasp-line yaw to [0, pi); the grasp axis is symmetric mod pi.

    [0, pi) keeps commanded yaws within a quarter turn of the arm's home wrist
    yaw (pi/2), minimizing wrist travel.
    """
    return yaw % math.pi


def circular_err_deg(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(math.degrees(d))


@dataclass
class EpisodeResult:
    object_type: str
    obj_start: tuple            # (x, y, yaw)
    target: tuple               # (x, y)
    estimator: str
    est_class: str
    class_correct: bool
    est_pos_err_mm: float
    est_yaw_err_deg: float | None   # only for cube
    success: dict               # tolerance (m) -> bool
    final_dist_m: float
    failure_mode: str
    phase_reached: str
    max_jac_cond: float
    ik_pos_err_mm_max: float

    def to_dict(self):
        d = dict(self.__dict__)
        d["obj_start"] = list(self.obj_start)
        d["target"] = list(self.target)
        return d


class PickPlaceController:
    def __init__(self, sim: PickPlaceSim, cfg):
        self.sim = sim
        self.cfg = cfg.controller
        ik = cfg.ik
        self.solver = IKSolver(
            sim.model,
            site_name="tcp",
            damping=ik.damping,
            max_iters=ik.max_iters,
            tol_pos=ik.tol_pos,
            tol_ori=ik.tol_ori,
            step_max=ik.step_max,
            nullspace_gain=ik.nullspace_gain,
        )
        self.max_jac_cond = 0.0
        self.ik_pos_err_max = 0.0

    def reset_diagnostics(self):
        self.max_jac_cond = 0.0
        self.ik_pos_err_max = 0.0

    def move_to(self, pos, yaw: float, hold_steps: int = 120) -> bool:
        """IK to (pos, top-down yaw), then joint-space interpolation. False = IK failed."""
        sim = self.sim
        res = self.solver.solve(
            np.asarray(pos),
            topdown_quat(yaw),
            q_init=sim.arm_qpos,
            q_posture=sim.home_arm_qpos,
        )
        self.max_jac_cond = max(self.max_jac_cond, res.jac_cond)
        self.ik_pos_err_max = max(self.ik_pos_err_max, res.pos_err)
        if not res.success:
            return False
        q_from, q_to = sim.arm_qpos, res.qpos
        n_steps = max(
            int(np.abs(q_to - q_from).max() / (self.cfg.joint_speed * sim.dt)), 1
        )
        for k in range(1, n_steps + 1):
            sim.set_arm_ctrl(q_from + (q_to - q_from) * (k / n_steps))
            sim.step()
        sim.step(hold_steps)
        return True

    def set_gripper(self, open_: bool):
        self.sim.set_gripper_ctrl(
            self.cfg.gripper_open if open_ else self.cfg.gripper_closed
        )
        self.sim.step(self.cfg.settle_steps)


def run_episode(
    sim: PickPlaceSim,
    controller: PickPlaceController,
    estimator,
    object_type: str,
    obj_xy_yaw: tuple,
    target_xy: tuple,
    tolerances: list,
) -> EpisodeResult:
    cfg = controller.cfg
    sim.reset(object_type, obj_xy_yaw, target_xy)
    controller.reset_diagnostics()

    # --- perception (the only object-state input the controller receives) ---
    est: PoseEstimate = estimator.estimate(sim)
    gt_pos, gt_yaw = sim.gt_object_pose()
    est_pos_err_mm = float(np.linalg.norm(est.pos - gt_pos) * 1000)
    est_yaw_err = (
        circular_err_deg(est.yaw, gt_yaw) if object_type == "cube" else None
    )

    spec = sim.specs[est.obj_class]  # grasp parameters from *predicted* class
    grasp_yaw = wrap_grasp_yaw(est.yaw) if spec.has_yaw else math.pi / 2
    ex, ey = est.pos[0], est.pos[1]
    tx, ty = target_xy
    true_rest_z = sim.specs[object_type].rest_z
    hover = cfg.hover_z
    place_z = spec.grasp_z + cfg.place_z_offset

    def result(failure_mode: str, phase: str) -> EpisodeResult:
        obj_pos, _ = sim.gt_object_pose()
        goal = np.array([tx, ty, true_rest_z])
        dist = float(np.linalg.norm(obj_pos - goal))
        return EpisodeResult(
            object_type=object_type,
            obj_start=tuple(obj_xy_yaw),
            target=tuple(target_xy),
            estimator=getattr(estimator, "name", "unknown"),
            est_class=est.obj_class,
            class_correct=est.obj_class == object_type,
            est_pos_err_mm=est_pos_err_mm,
            est_yaw_err_deg=est_yaw_err,
            success={tol: failure_mode == "none" and dist <= tol for tol in tolerances},
            final_dist_m=dist,
            failure_mode=failure_mode,
            phase_reached=phase,
            max_jac_cond=controller.max_jac_cond,
            ik_pos_err_mm_max=controller.ik_pos_err_max * 1000,
        )

    # --- act ---
    waypoints = [
        ("pre_grasp", (ex, ey, hover), grasp_yaw),
        ("descend", (ex, ey, spec.grasp_z), grasp_yaw),
    ]
    for phase, pos, yaw in waypoints:
        if not controller.move_to(pos, yaw):
            return result("ik_failure", phase)

    controller.set_gripper(open_=False)

    if not controller.move_to((ex, ey, hover), grasp_yaw):
        return result("ik_failure", "lift")
    obj_z = sim.gt_object_pose()[0][2]
    if obj_z < true_rest_z + cfg.lift_check_dz:
        return result("grasp_miss", "lift")

    if not controller.move_to((tx, ty, hover), grasp_yaw):
        return result("ik_failure", "transfer")
    obj_z = sim.gt_object_pose()[0][2]
    if obj_z < true_rest_z + cfg.lift_check_dz:
        return result("drop", "transfer")

    if not controller.move_to((tx, ty, place_z), grasp_yaw):
        return result("ik_failure", "lower")
    controller.set_gripper(open_=True)
    if not controller.move_to((tx, ty, hover), grasp_yaw):
        return result("ik_failure", "retreat")
    sim.step(250)  # let the object settle before measuring

    obj_pos, _ = sim.gt_object_pose()
    goal = np.array([tx, ty, true_rest_z])
    dist = float(np.linalg.norm(obj_pos - goal))
    return result("none" if dist <= max(tolerances) else "place_miss", "retreat")
