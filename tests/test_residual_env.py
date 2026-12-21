"""Tests for the residual-correction Gymnasium env (an unused experiment)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from vision_pick_place.control.pick_place import EpisodeResult
from vision_pick_place.control.residual_env import (
    ACTION_DIM,
    OBS_DIM,
    PickPlaceResidualEnv,
    ResidualObs,
    _lift_success,
)


def test_obs_dim_constant():
    assert OBS_DIM == 14
    assert ACTION_DIM == 3


def test_residual_obs_packs_to_14():
    obs = ResidualObs(
        est_pos=np.zeros(3, dtype=np.float32),
        est_yaw=0.1,
        arm_qpos=np.zeros(7, dtype=np.float32),
        gripper=1.0,
        target_xy=np.array([0.4, 0.1], dtype=np.float32),
    ).as_array()
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert obs[3] == pytest.approx(0.1)
    assert obs[-2:] == pytest.approx([0.4, 0.1])


def test_lift_success_helper():
    def _er(failure_mode, phase):
        return EpisodeResult(
            object_type="cube",
            obj_start=(0.5, 0.0, 0.0),
            target=(0.4, 0.1),
            estimator="t",
            est_class="cube",
            class_correct=True,
            est_pos_err_mm=0.0,
            est_yaw_err_deg=0.0,
            success={0.05: failure_mode == "none"},
            final_dist_m=0.0,
            failure_mode=failure_mode,
            phase_reached=phase,
            max_jac_cond=1.0,
            ik_pos_err_mm_max=0.0,
        )

    assert _lift_success(_er("none", "retreat"))
    assert _lift_success(_er("drop", "transfer"))
    assert _lift_success(_er("place_miss", "retreat"))
    assert not _lift_success(_er("grasp_miss", "lift"))
    assert not _lift_success(_er("ik_failure", "pre_grasp"))


def test_spaces_without_mujoco_sim():
    """Space shapes must be correct even when sim construction is mocked."""
    mock_sim = MagicMock()
    mock_sim.arm_qpos = np.zeros(7, dtype=np.float64)
    mock_sim.data.ctrl = np.zeros(8, dtype=np.float64)
    mock_sim.data.ctrl[7] = 255.0
    mock_sim.specs = {
        "cube": SimpleNamespace(rest_z=0.025, grasp_z=0.022, has_yaw=True),
        "cylinder": SimpleNamespace(rest_z=0.04, grasp_z=0.042, has_yaw=False),
        "sphere": SimpleNamespace(rest_z=0.03, grasp_z=0.03, has_yaw=False),
    }
    mock_sim.model = MagicMock()
    mock_sim.home_arm_qpos = np.zeros(7)

    # Avoid real MuJoCo / IK in __init__ by injecting a fake controller later.
    # PickPlaceController needs a real model for IKSolver — patch that path.
    from unittest.mock import patch

    cfg = MagicMock()
    cfg.controller = SimpleNamespace(
        hover_z=0.18,
        place_z_offset=0.01,
        joint_speed=1.2,
        settle_steps=1,
        lift_check_dz=0.035,
        gripper_open=255,
        gripper_closed=0,
    )
    cfg.ik = SimpleNamespace(
        damping=0.05,
        max_iters=1,
        tol_pos=0.001,
        tol_ori=0.01,
        step_max=0.3,
        nullspace_gain=0.05,
    )
    cfg.eval = SimpleNamespace(success_tolerances=[0.05, 0.025])
    cfg.workspace = SimpleNamespace(x=[0.35, 0.62], y=[-0.22, 0.22], min_obj_target_dist=0.12)
    cfg.objects = SimpleNamespace(
        cube=SimpleNamespace(rest_z=0.025, grasp_z=0.022, has_yaw=True),
        cylinder=SimpleNamespace(rest_z=0.04, grasp_z=0.042, has_yaw=False),
        sphere=SimpleNamespace(rest_z=0.03, grasp_z=0.03, has_yaw=False),
    )

    with patch("vision_pick_place.control.residual_env.PickPlaceController") as Ctrl:
        Ctrl.return_value = MagicMock()
        env = PickPlaceResidualEnv(sim=mock_sim, cfg=cfg, noise=None)
        assert env.observation_space.shape == (OBS_DIM,)
        assert env.action_space.shape == (ACTION_DIM,)
        assert env.action_space.low[0] == pytest.approx(-0.03)
        assert env.action_space.high[0] == pytest.approx(0.03)
        env.close()


def test_reset_obs_shapes(sim, cfg):
    env = PickPlaceResidualEnv(sim=sim, cfg=cfg, noise=None)
    try:
        obs, info = env.reset(seed=0)
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert "object_type" in info
        assert "target_xy" in info
        assert env.observation_dim == OBS_DIM
        assert len(info["target_xy"]) == 2
    finally:
        # Do not close shared session sim.
        env._owns_sim = False
        env.close()


def test_reset_with_noise_uses_noisy_estimator(sim, cfg):
    env = PickPlaceResidualEnv(sim=sim, cfg=cfg, noise=(0.015, 8.0))
    try:
        obs, info = env.reset(seed=1)
        assert obs.shape == (OBS_DIM,)
        assert "noisy" in info["estimator"]
    finally:
        env._owns_sim = False
        env.close()
