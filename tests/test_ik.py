"""IK verification against forward kinematics (no vision, no dynamics)."""

import math

import numpy as np
import pytest

from p2a.control.ik import IKSolver, topdown_quat


@pytest.fixture(scope="module")
def solver(sim):
    return IKSolver(sim.model)


def test_fk_ik_roundtrip_random_targets(sim, solver, cfg):
    """FK(IK(x)) == x within tolerance for random reachable targets."""
    rng = np.random.default_rng(0)
    ws = cfg.workspace
    for _ in range(25):
        target = np.array(
            [rng.uniform(*ws.x), rng.uniform(*ws.y), rng.uniform(0.02, 0.25)]
        )
        quat = topdown_quat(rng.uniform(0, math.pi))
        res = solver.solve(target, quat, q_init=sim.home_arm_qpos)
        assert res.success, f"IK failed for reachable target {target}"
        pos, _ = solver.fk(res.qpos)
        assert np.linalg.norm(pos - target) < 2e-3

def test_ik_respects_joint_limits(sim, solver, cfg):
    rng = np.random.default_rng(1)
    ws = cfg.workspace
    for _ in range(10):
        target = np.array(
            [rng.uniform(*ws.x), rng.uniform(*ws.y), rng.uniform(0.02, 0.25)]
        )
        res = solver.solve(
            target, topdown_quat(rng.uniform(0, math.pi)), q_init=sim.home_arm_qpos
        )
        assert np.all(res.qpos >= solver.q_lo - 1e-9)
        assert np.all(res.qpos <= solver.q_hi + 1e-9)


def test_ik_unreachable_target_reports_failure(sim, solver):
    res = solver.solve(
        np.array([1.5, 0.0, 0.02]), topdown_quat(0.0), q_init=sim.home_arm_qpos
    )
    assert not res.success
    assert res.pos_err > 0.1


def test_ik_deterministic(sim, solver):
    target = np.array([0.5, 0.1, 0.05])
    quat = topdown_quat(0.7)
    r1 = solver.solve(target, quat, q_init=sim.home_arm_qpos)
    r2 = solver.solve(target, quat, q_init=sim.home_arm_qpos)
    assert np.array_equal(r1.qpos, r2.qpos)


def test_topdown_quat_geometry():
    """topdown_quat(yaw) points TCP z down; closing axis rotates with yaw."""
    import mujoco

    for yaw in (0.0, 0.4, math.pi / 2, 2.0):
        q = topdown_quat(yaw)
        mat = np.empty(9)
        mujoco.mju_quat2Mat(mat, q)
        R = mat.reshape(3, 3)
        assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-9)  # z-axis down
        expected_y = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        assert np.allclose(R[:, 1], expected_y, atol=1e-9)
