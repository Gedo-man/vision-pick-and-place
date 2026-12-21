import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vision_pick_place.vision.model import PoseNet, pose_loss


@pytest.fixture(scope="module")
def net():
    return PoseNet(pretrained=False)


def test_forward_shapes(net):
    x = torch.randn(4, 3, 224, 224)
    out = net(x)
    assert out["class_logits"].shape == (4, 3)
    assert out["pos"].shape == (4, 3)
    assert out["yaw"].shape == (4, 2)


def _target(classes, yaws):
    n = len(classes)
    return {
        "class": torch.tensor(classes),
        "pos": torch.randn(n, 3),
        "yaw": torch.stack(
            [torch.tensor([np.sin(y), np.cos(y)], dtype=torch.float32) for y in yaws]
        ),
        "yaw_mask": torch.tensor(
            [1.0 if c == 0 else 0.0 for c in classes]  # class 0 = cube
        ),
    }


def test_yaw_loss_masked_out_for_symmetric_objects(net):
    """A batch with no cubes must contribute zero yaw loss (no NaN)."""
    x = torch.randn(3, 3, 224, 224)
    t = _target([1, 2, 1], [0.0, 0.0, 0.0])
    out = net(x)
    total, parts = pose_loss(out, t, pos_weight=10.0, yaw_weight=2.0)
    assert parts["yaw"] == 0.0
    assert torch.isfinite(total)


def test_loss_finite_mixed_batch(net):
    x = torch.randn(6, 3, 224, 224)
    t = _target([0, 1, 2, 0, 1, 2], [0.3, 0, 0, -2.0, 0, 0])
    total, parts = pose_loss(net(x), t, pos_weight=10.0, yaw_weight=2.0)
    assert torch.isfinite(total)
    assert parts["yaw"] > 0.0


def test_one_gradient_step_reduces_loss(net):
    """Sanity: the model can fit a single batch."""
    torch.manual_seed(0)
    x = torch.randn(8, 3, 224, 224)
    t = _target([0, 1, 2, 0, 1, 2, 0, 1], [0.5, 0, 0, 1.0, 0, 0, -0.5, 0])
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    losses = []
    for _ in range(10):
        opt.zero_grad()
        loss, _ = pose_loss(net(x), t, 10.0, 2.0)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
