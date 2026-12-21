import numpy as np
import pytest
from conftest import gl_available

from vision_pick_place.sim import OBJECT_TYPES


@pytest.mark.parametrize("obj", OBJECT_TYPES)
def test_object_settles_at_rest_height(sim, obj):
    sim.reset(obj, (0.5, 0.05, 0.4), (0.4, -0.1))
    pos, yaw = sim.gt_object_pose()
    assert abs(pos[0] - 0.5) < 0.01
    assert abs(pos[1] - 0.05) < 0.01
    assert abs(pos[2] - sim.specs[obj].rest_z) < 0.005
    if sim.specs[obj].has_yaw:
        assert abs(yaw - 0.4) < 0.05


def test_gt_yaw_roundtrip(sim):
    for yaw in (-2.5, -0.3, 0.0, 1.2, 3.0):
        sim.reset("cube", (0.5, 0.0, yaw), (0.4, -0.1), settle_steps=0)
        _, got = sim.gt_object_pose()
        assert abs((got - yaw + np.pi) % (2 * np.pi) - np.pi) < 1e-6


def test_inactive_objects_parked_away(sim):
    sim.reset("cube", (0.5, 0.0, 0.0), (0.4, -0.1))
    for other in ("cylinder", "sphere"):
        pos, _ = sim.gt_object_pose(other)
        assert pos[0] > 1.5, f"{other} not parked: {pos}"


def test_reset_is_deterministic(sim):
    sim.reset("cylinder", (0.45, -0.1, 0.2), (0.55, 0.1))
    q1 = sim.data.qpos.copy()
    sim.reset("cylinder", (0.45, -0.1, 0.2), (0.55, 0.1))
    assert np.array_equal(q1, sim.data.qpos)


def test_arm_holds_home_pose_after_settle(sim):
    sim.reset("sphere", (0.5, 0.1, 0.0), (0.4, -0.1))
    assert np.abs(sim.arm_qpos - sim.home_arm_qpos).max() < 0.02


def test_render_shape_and_content(sim, cfg):
    if not gl_available(sim):
        pytest.skip("no GL context available")
    sim.reset("cube", (0.5, 0.0, 0.0), (0.4, -0.1))
    img = sim.render(size=cfg.sim.render_size)
    assert img.shape == (cfg.sim.render_size, cfg.sim.render_size, 3)
    assert img.dtype == np.uint8
    # red cube must be visible: red-dominant pixels present
    red = (img[:, :, 0].astype(int) - img[:, :, 1] > 60) & (
        img[:, :, 0].astype(int) - img[:, :, 2] > 60
    )
    assert red.sum() > 50


def test_visual_randomization_reversible(sim):
    if not gl_available(sim):
        pytest.skip("no GL context available")
    sim.reset("cube", (0.5, 0.0, 0.0), (0.4, -0.1))
    base = sim.render(size=128).copy()
    sim.randomize_visuals(np.random.default_rng(7))
    randomized = sim.render(size=128).copy()
    assert np.abs(base.astype(int) - randomized.astype(int)).max() > 10
    sim.reset_visuals()
    restored = sim.render(size=128)
    # GPU rasterization can jitter a few pixels by +/-1 after state changes;
    # anything beyond that means the defaults were not restored
    assert np.abs(base.astype(int) - restored.astype(int)).max() <= 2
