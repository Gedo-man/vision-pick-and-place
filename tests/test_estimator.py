import numpy as np

from vision_pick_place.vision.estimator import GroundTruthEstimator, NoisyEstimator


def test_ground_truth_matches_sim(sim):
    sim.reset("cube", (0.5, -0.1, 0.9), (0.4, 0.1))
    est = GroundTruthEstimator().estimate(sim)
    pos, yaw = sim.gt_object_pose()
    assert np.array_equal(est.pos, pos)
    assert est.yaw == yaw
    assert est.obj_class == "cube"


def test_noisy_estimator_statistics(sim):
    """Injected noise matches the requested sigma (validates the ablation axis)."""
    sim.reset("cube", (0.5, 0.0, 0.0), (0.4, 0.1))
    gt_pos, gt_yaw = sim.gt_object_pose()
    est = NoisyEstimator(0.02, 10.0, np.random.default_rng(0))
    pos_devs, yaw_devs = [], []
    for _ in range(2000):
        e = est.estimate(sim)
        pos_devs.append(e.pos - gt_pos)
        yaw_devs.append(e.yaw - gt_yaw)
    pos_std = np.std(np.array(pos_devs), axis=0)
    assert np.allclose(pos_std, 0.02, rtol=0.15)
    assert np.isclose(np.std(yaw_devs), np.radians(10.0), rtol=0.15)


def test_noisy_estimator_seeded_reproducible(sim):
    sim.reset("sphere", (0.5, 0.0, 0.0), (0.4, 0.1))
    a = NoisyEstimator(0.01, 5.0, np.random.default_rng(42)).estimate(sim)
    b = NoisyEstimator(0.01, 5.0, np.random.default_rng(42)).estimate(sim)
    assert np.array_equal(a.pos, b.pos)
    assert a.yaw == b.yaw


def test_zero_noise_is_ground_truth(sim):
    sim.reset("cylinder", (0.45, 0.1, 0.0), (0.55, -0.1))
    est = NoisyEstimator(0.0, 0.0, np.random.default_rng(1)).estimate(sim)
    pos, yaw = sim.gt_object_pose()
    assert np.allclose(est.pos, pos)
    assert np.isclose(est.yaw, yaw)
