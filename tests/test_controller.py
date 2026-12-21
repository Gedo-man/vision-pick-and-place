import math

import numpy as np
import pytest

from vision_pick_place.control.pick_place import (
    PickPlaceController,
    run_episode,
    wrap_grasp_yaw,
)
from vision_pick_place.sim import OBJECT_TYPES
from vision_pick_place.vision.estimator import GroundTruthEstimator, PoseEstimate

TOLS = [0.05, 0.025]


@pytest.fixture(scope="module")
def controller(sim, cfg):
    return PickPlaceController(sim, cfg)


def test_wrap_grasp_yaw_range_and_equivalence():
    for yaw in np.linspace(-4, 4, 33):
        w = wrap_grasp_yaw(float(yaw))
        assert 0.0 <= w < math.pi
        # same grasp line: difference is a multiple of pi
        assert abs(math.sin(w - yaw)) < 1e-9


@pytest.mark.parametrize("obj", OBJECT_TYPES)
def test_ground_truth_pick_place_succeeds(sim, controller, obj):
    """Control verification: with perfect pose input, pick-and-place succeeds."""
    r = run_episode(
        sim,
        controller,
        GroundTruthEstimator(),
        obj,
        (0.5, -0.08, 0.6),
        (0.42, 0.14),
        TOLS,
    )
    assert r.failure_mode == "none", f"{obj}: {r.failure_mode} at {r.phase_reached}"
    assert r.success[0.05] and r.success[0.025]
    assert r.final_dist_m < 0.02


class _BiasedEstimator:
    """Ground truth with a fixed offset -- forces a grasp miss deterministically."""

    name = "biased"

    def __init__(self, dx):
        self.dx = dx

    def estimate(self, sim):
        pos, yaw = sim.gt_object_pose()
        return PoseEstimate(
            pos=pos + np.array([self.dx, 0, 0]), yaw=yaw, obj_class=sim.active_object
        )


def test_large_pose_error_classified_as_grasp_miss(sim, controller):
    r = run_episode(
        sim,
        controller,
        _BiasedEstimator(0.10),
        "cube",
        (0.5, 0.0, 0.0),
        (0.42, 0.14),
        TOLS,
    )
    assert r.failure_mode == "grasp_miss"
    assert not r.success[0.05]


def test_ik_failure_classified(sim, controller):
    """A target far outside the arm's reach must be reported as ik_failure."""
    r = run_episode(
        sim,
        controller,
        GroundTruthEstimator(),
        "cube",
        (0.5, 0.0, 0.0),
        (1.4, 0.0),
        TOLS,
    )
    assert r.failure_mode == "ik_failure"


def test_episode_result_serializable(sim, controller):
    import json

    r = run_episode(
        sim,
        controller,
        GroundTruthEstimator(),
        "sphere",
        (0.48, 0.1, 0.0),
        (0.55, -0.1),
        TOLS,
    )
    payload = json.dumps(r.to_dict())
    assert "final_dist_m" in payload
