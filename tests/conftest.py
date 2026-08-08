import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from p2a.config import load_config
from p2a.sim import PickPlaceSim


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def sim(cfg):
    s = PickPlaceSim(cfg)
    yield s
    s.close()


def gl_available(sim) -> bool:
    try:
        sim.render(size=64)
        return True
    except Exception:
        return False
