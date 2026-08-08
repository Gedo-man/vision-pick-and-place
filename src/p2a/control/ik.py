"""Damped-least-squares inverse kinematics for the Panda arm.

Iterative Jacobian IK with Tikhonov damping and a nullspace posture bias --
the same algorithm dm_control's inverse_kinematics utility implements. Runs
on a private MjData scratch buffer, so solving never disturbs the live sim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

N_ARM_JOINTS = 7
_JOINT_LIMIT_MARGIN = 0.005  # rad


def topdown_quat(yaw: float) -> np.ndarray:
    """TCP orientation with z-axis pointing straight down and gripper yaw `yaw`.

    Composition Rz(yaw) @ Rx(pi): the gripper closing axis (hand y) ends up
    along the world direction (sin yaw, -cos yaw, 0).
    """
    return np.array([0.0, math.cos(yaw / 2), math.sin(yaw / 2), 0.0])


@dataclass
class IKResult:
    qpos: np.ndarray
    success: bool
    iters: int
    pos_err: float          # m, at returned qpos
    ori_err: float          # rad
    jac_cond: float         # condition number of the 6x7 Jacobian at solution
    manipulability: float   # sqrt(det(J J^T)), Yoshikawa measure


class IKSolver:
    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "tcp",
        damping: float = 0.05,
        max_iters: int = 150,
        tol_pos: float = 1e-3,
        tol_ori: float = 1e-2,
        step_max: float = 0.3,
        nullspace_gain: float = 0.05,
    ):
        self.model = model
        self.damping = damping
        self.max_iters = max_iters
        self.tol_pos = tol_pos
        self.tol_ori = tol_ori
        self.step_max = step_max
        self.nullspace_gain = nullspace_gain

        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        assert self.site >= 0, f"site {site_name!r} not found"
        jids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")
            for i in range(N_ARM_JOINTS)
        ]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in jids])
        self.q_lo = model.jnt_range[jids, 0] + _JOINT_LIMIT_MARGIN
        self.q_hi = model.jnt_range[jids, 1] - _JOINT_LIMIT_MARGIN

        # private scratch buffer; qpos0 keeps free-joint quaternions valid
        self._data = mujoco.MjData(model)
        self._data.qpos[:] = model.qpos0

    # ------------------------------------------------------------------ internals

    def _fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Site position and orientation quaternion at arm configuration q."""
        d = self._data
        d.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, d.site_xmat[self.site])
        return d.site_xpos[self.site].copy(), quat

    def _error(self, target_pos, target_quat, q) -> np.ndarray:
        pos, quat = self._fk(q)
        err = np.empty(6)
        err[:3] = target_pos - pos
        # world-frame rotation vector of R_target @ R_site^T
        neg = np.empty(4)
        dq = np.empty(4)
        mujoco.mju_negQuat(neg, quat)
        mujoco.mju_mulQuat(dq, target_quat, neg)
        vel = np.empty(3)
        mujoco.mju_quat2Vel(vel, dq, 1.0)
        err[3:] = vel
        return err

    def _jacobian(self) -> np.ndarray:
        """6x7 site Jacobian at the scratch buffer's current configuration."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self._data, jacp, jacr, self.site)
        return np.vstack([jacp[:, self.dof_adr], jacr[:, self.dof_adr]])

    # -------------------------------------------------------------------- public

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics (position, quaternion) -- exposed for testing."""
        return self._fk(q)

    def solve(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        q_init: np.ndarray,
        q_posture: np.ndarray | None = None,
    ) -> IKResult:
        target_pos = np.asarray(target_pos, dtype=float)
        target_quat = np.asarray(target_quat, dtype=float)
        target_quat = target_quat / np.linalg.norm(target_quat)
        q = np.clip(np.asarray(q_init, dtype=float).copy(), self.q_lo, self.q_hi)
        if q_posture is None:
            q_posture = q_init

        eye6 = np.eye(6) * self.damping**2
        success = False
        iters = 0
        for iters in range(1, self.max_iters + 1):
            err = self._error(target_pos, target_quat, q)
            if (
                np.linalg.norm(err[:3]) < self.tol_pos
                and np.linalg.norm(err[3:]) < self.tol_ori
            ):
                success = True
                break
            J = self._jacobian()
            JJt_damped = J @ J.T + eye6
            dq = J.T @ np.linalg.solve(JJt_damped, err)
            # bias toward the posture reference in the nullspace of the task
            J_pinv = J.T @ np.linalg.inv(JJt_damped)
            dq += self.nullspace_gain * (
                (np.eye(N_ARM_JOINTS) - J_pinv @ J) @ (q_posture - q)
            )
            step = np.abs(dq).max()
            if step > self.step_max:
                dq *= self.step_max / step
            q = np.clip(q + dq, self.q_lo, self.q_hi)

        err = self._error(target_pos, target_quat, q)
        J = self._jacobian()
        sv = np.linalg.svd(J, compute_uv=False)
        return IKResult(
            qpos=q,
            success=success,
            iters=iters,
            pos_err=float(np.linalg.norm(err[:3])),
            ori_err=float(np.linalg.norm(err[3:])),
            jac_cond=float(sv[0] / max(sv[-1], 1e-12)),
            manipulability=float(np.prod(sv)),
        )
