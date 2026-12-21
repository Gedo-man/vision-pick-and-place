import copy
import json
import os

import numpy as np
import pytest
from conftest import gl_available


@pytest.fixture(scope="module")
def tiny_dataset(cfg, tmp_path_factory, sim):
    if not gl_available(sim):
        pytest.skip("no GL context available")
    from vision_pick_place.vision.dataset import generate

    tmp_cfg = copy.deepcopy(cfg)
    root = tmp_path_factory.mktemp("ds")
    tmp_cfg.dataset.root = str(root)
    generate(tmp_cfg, n_images=12, seed=123)
    return str(root), tmp_cfg


def test_labels_within_workspace(tiny_dataset, cfg):
    root, _ = tiny_dataset
    with open(os.path.join(root, "labels.json")) as f:
        payload = json.load(f)
    ws = cfg.workspace
    for r in payload["records"]:
        # settled pose can drift slightly past the sampled bounds
        assert ws.x[0] - 0.02 <= r["pos"][0] <= ws.x[1] + 0.02
        assert ws.y[0] - 0.02 <= r["pos"][1] <= ws.y[1] + 0.02
        assert 0.0 < r["pos"][2] < 0.06


def test_dataset_loads_and_normalizes(tiny_dataset):
    torch = pytest.importorskip("torch")
    from vision_pick_place.vision.dataset import PoseDataset

    root, tmp_cfg = tiny_dataset
    ds = PoseDataset(root, "train")
    x, t = ds[0]
    assert x.shape == (3, tmp_cfg.sim.image_size, tmp_cfg.sim.image_size)
    assert t["pos"].shape == (3,)
    assert torch.all(t["pos"].abs() < 1.5)  # normalized coords near [-1, 1]
    assert t["yaw"].shape == (2,)
    assert np.isclose(np.linalg.norm(t["yaw"].numpy()), 1.0, atol=1e-5)


def test_yaw_mask_only_for_cube(tiny_dataset):
    pytest.importorskip("torch")
    from vision_pick_place.vision.dataset import PoseDataset

    root, _ = tiny_dataset
    ds = PoseDataset(root, "train")
    for i in range(len(ds)):
        _, t = ds[i]
        cls = ds.meta["classes"][t["class"]]
        assert (t["yaw_mask"].item() == 1.0) == (cls == "cube")


def test_generation_deterministic_labels(cfg, tmp_path_factory, sim):
    if not gl_available(sim):
        pytest.skip("no GL context available")
    from vision_pick_place.vision.dataset import generate

    labels = []
    for name in ("a", "b"):
        tmp_cfg = copy.deepcopy(cfg)
        root = tmp_path_factory.mktemp(name)
        tmp_cfg.dataset.root = str(root)
        generate(tmp_cfg, n_images=6, seed=7)
        with open(os.path.join(str(root), "labels.json")) as f:
            labels.append(json.load(f)["records"])
    assert labels[0] == labels[1]
