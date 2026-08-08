"""Gymnasium-style wrapper scaffold for Phase 2 residual / pose-conditioned RL.

Not a full training env yet — observation/action spaces and reward hooks are
defined so SB3/CleanRL can plug in without rewriting PickPlaceSim.

Success bar: beat results/failure_characterization.json on the same noise grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Phase2Obs:
    """Low-dimensional observation for pose-conditioned control."""

    est_pos: np.ndarray  # (3,)
    est_yaw: float
    arm_qpos: np.ndarray
    gripper: float
    target_xy: np.ndarray  # (2,)


class PickPlaceEnvStub:
    """Thin adapter sketch. Wire to PickPlaceSim in a follow-up commit.

    Observation: pose estimate + proprioception (design 1 in PHASE_2.md).
    Action: residual delta on top of classical IK waypoints (lowest risk).
    """

    metadata = {"render_modes": []}

    def __init__(self, sim: Any | None = None, cfg: Any | None = None):
        self.sim = sim
        self.cfg = cfg
        # Placeholder spaces — replace with gymnasium.spaces when dependency added.
        self.observation_dim = 3 + 1 + 7 + 1 + 2  # pos, yaw, qpos, grip, target
        self.action_dim = 3  # residual xyz at TCP for residual-on-IK

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict]:
        del seed
        obs = np.zeros(self.observation_dim, dtype=np.float32)
        return obs, {"phase": "reset", "implemented": False}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        del action
        obs = np.zeros(self.observation_dim, dtype=np.float32)
        # reward / termination intentionally unimplemented until Gymnasium wired
        return obs, 0.0, False, False, {"implemented": False}

    def close(self) -> None:
        if self.sim is not None and hasattr(self.sim, "close"):
            self.sim.close()
