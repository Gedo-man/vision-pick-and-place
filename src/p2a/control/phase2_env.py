"""Gymnasium env for Phase 2 residual-on-IK learning.

v0 MDP (options / sparse episodic / contextual bandit):
  - ``reset`` samples a Phase-1 episode layout and returns a pose+proprio obs.
  - ``step(action)`` adds a clipped residual (m) to the estimate seen at reset,
    then runs the classical ``run_episode`` path once and terminates.

One RL transition = one full pick-and-place episode. This matches residual-on-IK
and keeps Phase-2 eval honest against the Phase-1 controller + harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PickPlaceResidualEnv requires gymnasium. "
        "Install with: pip install gymnasium"
    ) from exc

from p2a.config import load_config
from p2a.control.pick_place import EpisodeResult, PickPlaceController, run_episode
from p2a.eval.episodes import sample_episode
from p2a.sim import OBJECT_TYPES, PickPlaceSim
from p2a.vision.estimator import (
    GroundTruthEstimator,
    NoisyEstimator,
    PoseEstimate,
)

OBS_DIM = 14  # pos(3) + yaw(1) + arm_qpos(7) + gripper(1) + target_xy(2)
ACTION_DIM = 3  # residual delta xyz (m)
DEFAULT_RESIDUAL_CLIP = 0.03  # m
DEFAULT_STEP_PENALTY = -0.05


@dataclass
class Phase2Obs:
    """Low-dimensional observation for pose-conditioned control."""

    est_pos: np.ndarray  # (3,)
    est_yaw: float
    arm_qpos: np.ndarray
    gripper: float
    target_xy: np.ndarray  # (2,)

    def as_array(self) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(self.est_pos, dtype=np.float32).reshape(3),
                np.array([self.est_yaw], dtype=np.float32),
                np.asarray(self.arm_qpos, dtype=np.float32).reshape(7),
                np.array([self.gripper], dtype=np.float32),
                np.asarray(self.target_xy, dtype=np.float32).reshape(2),
            ]
        ).astype(np.float32)


class _FixedPoseEstimator:
    """Returns a frozen PoseEstimate (estimate + residual) into run_episode."""

    name = "fixed_residual"

    def __init__(self, estimate: PoseEstimate):
        self._estimate = estimate

    def estimate(self, sim: PickPlaceSim) -> PoseEstimate:
        del sim
        return self._estimate


def _lift_success(result: EpisodeResult) -> bool:
    """True if the object cleared the post-grasp lift check."""
    if result.failure_mode in ("none", "drop", "place_miss"):
        return True
    return result.failure_mode == "ik_failure" and result.phase_reached in (
        "transfer",
        "lower",
        "open",
        "retreat",
    )


def _make_base_estimator(
    noise: tuple[float, float] | None,
    rng: np.random.Generator,
):
    if noise is None:
        return GroundTruthEstimator()
    pos_sigma, yaw_sigma_deg = float(noise[0]), float(noise[1])
    if pos_sigma <= 0.0 and yaw_sigma_deg <= 0.0:
        return GroundTruthEstimator()
    return NoisyEstimator(pos_sigma, yaw_sigma_deg, rng)


class PickPlaceResidualEnv(gym.Env):
    """Residual-on-IK pick-and-place env (one ``step`` = one ``run_episode``).

    Observation (14,): estimated object pos (3) + yaw (1) + arm qpos (7)
    + gripper (1, ctrl normalized by open value) + target_xy (2).

    Action (3,): residual delta xyz in meters, clipped to ``±residual_clip``,
    added to the pose estimate from ``reset`` before classical IK waypoints.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        sim: PickPlaceSim | None = None,
        cfg: Any | None = None,
        *,
        noise: tuple[float, float] | None = None,
        residual_clip: float = DEFAULT_RESIDUAL_CLIP,
        step_penalty: float = DEFAULT_STEP_PENALTY,
        place_tol: float | None = None,
        objects: tuple[str, ...] = OBJECT_TYPES,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else load_config()
        self._owns_sim = sim is None
        self.sim = sim if sim is not None else PickPlaceSim(self.cfg)
        self.controller = PickPlaceController(self.sim, self.cfg)
        self.noise = noise
        self.residual_clip = float(residual_clip)
        self.step_penalty = float(step_penalty)
        tols = list(self.cfg.eval.success_tolerances)
        self.tolerances = tols
        self.place_tol = float(place_tol if place_tol is not None else max(tols))
        self.objects = tuple(objects)
        self._gripper_open = float(self.cfg.controller.gripper_open)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-self.residual_clip,
            high=self.residual_clip,
            shape=(ACTION_DIM,),
            dtype=np.float32,
        )

        # Compat aliases used by the earlier stub.
        self.observation_dim = OBS_DIM
        self.action_dim = ACTION_DIM

        self._base_estimator = GroundTruthEstimator()
        self._object_type: str | None = None
        self._obj_xy_yaw: tuple | None = None
        self._target_xy: tuple | None = None
        self._estimate: PoseEstimate | None = None

    def _gripper_obs(self) -> float:
        return float(self.sim.data.ctrl[7] / max(self._gripper_open, 1.0))

    def _pack_obs(self, est: PoseEstimate, target_xy: tuple) -> np.ndarray:
        return Phase2Obs(
            est_pos=np.asarray(est.pos, dtype=np.float32),
            est_yaw=float(est.yaw),
            arm_qpos=self.sim.arm_qpos.astype(np.float32),
            gripper=self._gripper_obs(),
            target_xy=np.asarray(target_xy[:2], dtype=np.float32),
        ).as_array()

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        del options
        # Re-bind noise RNG to env rng so seeded resets are reproducible.
        self._base_estimator = _make_base_estimator(self.noise, self.np_random)

        obj_idx = int(self.np_random.integers(0, len(self.objects)))
        self._object_type = self.objects[obj_idx]
        self._obj_xy_yaw, self._target_xy = sample_episode(
            self.np_random, self.cfg.workspace
        )
        self.sim.reset(self._object_type, self._obj_xy_yaw, self._target_xy)
        self._estimate = self._base_estimator.estimate(self.sim)

        obs = self._pack_obs(self._estimate, self._target_xy)
        info = {
            "object_type": self._object_type,
            "obj_xy_yaw": self._obj_xy_yaw,
            "target_xy": self._target_xy,
            "estimator": getattr(self._base_estimator, "name", "unknown"),
            "mdp": "bandit_residual_on_ik",
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._estimate is None or self._object_type is None:
            raise RuntimeError("Call reset() before step().")

        residual = np.asarray(action, dtype=np.float64).reshape(3)
        residual = np.clip(residual, -self.residual_clip, self.residual_clip)

        adj = PoseEstimate(
            pos=np.asarray(self._estimate.pos, dtype=np.float64) + residual,
            yaw=float(self._estimate.yaw),
            obj_class=self._estimate.obj_class,
            class_probs=self._estimate.class_probs,
        )
        estimator = _FixedPoseEstimator(adj)

        result = run_episode(
            self.sim,
            self.controller,
            estimator,
            self._object_type,
            self._obj_xy_yaw,
            self._target_xy,
            self.tolerances,
        )

        lifted = _lift_success(result)
        placed = bool(result.success.get(self.place_tol, False))
        reward = self.step_penalty
        if lifted:
            reward += 1.0
        if placed:
            reward += 1.0

        obs = self._pack_obs(adj, self._target_xy)
        terminated = True  # one run_episode per RL step
        truncated = False
        info = {
            "episode_result": result.to_dict(),
            "failure_mode": result.failure_mode,
            "phase_reached": result.phase_reached,
            "lift_success": lifted,
            "place_success": placed,
            "residual": residual.tolist(),
            "reward_terms": {
                "step_penalty": self.step_penalty,
                "lift": 1.0 if lifted else 0.0,
                "place": 1.0 if placed else 0.0,
            },
            "mdp": "bandit_residual_on_ik",
        }
        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        if self._owns_sim and self.sim is not None:
            self.sim.close()
            self.sim = None


# Back-compat alias for the pre-Gymnasium stub name.
PickPlaceEnvStub = PickPlaceResidualEnv
