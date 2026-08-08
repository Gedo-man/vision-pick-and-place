"""MuJoCo pick-and-place scene wrapper.

One compiled model contains the Panda plus all three object types; the two
inactive objects are parked behind the observation camera each episode.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import mujoco
import numpy as np

from p2a.config import repo_path

OBJECT_TYPES = ("cube", "cylinder", "sphere")

# Park spots for inactive objects: behind the observation camera (x=1.05),
# outside its frustum and far from the arm.
_PARK = {
    "cube": (1.8, 0.4, 0.025),
    "cylinder": (1.8, 0.0, 0.04),
    "sphere": (1.8, -0.4, 0.03),
}

N_ARM_JOINTS = 7


def yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


@dataclass
class ObjectSpec:
    name: str
    rest_z: float
    grasp_z: float
    has_yaw: bool


class PickPlaceSim:
    def __init__(self, cfg):
        self.cfg = cfg
        xml = cfg.sim.xml
        if not os.path.isabs(xml):
            xml = repo_path(xml)
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)

        self.specs = {
            name: ObjectSpec(name, spec.rest_z, spec.grasp_z, spec.has_yaw)
            for name, spec in vars(cfg.objects).items()
        }

        # ids and addresses
        self.arm_joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")
            for i in range(N_ARM_JOINTS)
        ]
        self.arm_qpos_adr = np.array(
            [self.model.jnt_qposadr[j] for j in self.arm_joint_ids]
        )
        self.arm_dof_adr = np.array(
            [self.model.jnt_dofadr[j] for j in self.arm_joint_ids]
        )
        self.tcp_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.target_site = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_marker"
        )
        self.obj_qpos_adr = {}
        self.obj_body_id = {}
        for name in OBJECT_TYPES:
            jid = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, f"obj_{name}_joint"
            )
            self.obj_qpos_adr[name] = self.model.jnt_qposadr[jid]
            self.obj_body_id[name] = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{name}"
            )

        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.home_qpos = self.model.key_qpos[key].copy()
        self.home_ctrl = self.model.key_ctrl[key].copy()
        self.home_arm_qpos = self.home_qpos[self.arm_qpos_adr].copy()

        # saved visual defaults so randomization is reversible
        self._default_light_pos = self.model.light_pos.copy()
        self._default_light_diffuse = self.model.light_diffuse.copy()
        self._default_mat_rgba = self.model.mat_rgba.copy()

        self._renderers: dict[int, mujoco.Renderer] = {}
        self.active_object: str | None = None
        self.step_hook = None  # optional callable(sim), invoked after every mj_step

    # ------------------------------------------------------------------ setup

    def reset(
        self,
        object_type: str,
        obj_xy_yaw: tuple[float, float, float],
        target_xy: tuple[float, float],
        settle_steps: int = 100,
    ) -> None:
        """Reset to the home keyframe with one active object and a place target."""
        assert object_type in OBJECT_TYPES, object_type
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.ctrl[:] = self.home_ctrl

        for name in OBJECT_TYPES:
            adr = self.obj_qpos_adr[name]
            if name == object_type:
                x, y, yaw = obj_xy_yaw
                pos = (x, y, self.specs[name].rest_z + 0.001)
                quat = yaw_to_quat(yaw)
            else:
                pos = _PARK[name]
                quat = (1.0, 0.0, 0.0, 0.0)
            self.data.qpos[adr : adr + 3] = pos
            self.data.qpos[adr + 3 : adr + 7] = quat

        self.model.site_pos[self.target_site] = (target_xy[0], target_xy[1], 0.0006)
        self.active_object = object_type
        mujoco.mj_forward(self.model, self.data)
        self.step(settle_steps)

    # ------------------------------------------------------------- state access

    def gt_object_pose(self, object_type: str | None = None):
        """Ground-truth object position (3,) and yaw (rad) from the simulator."""
        name = object_type or self.active_object
        adr = self.obj_qpos_adr[name]
        pos = self.data.qpos[adr : adr + 3].copy()
        yaw = quat_to_yaw(self.data.qpos[adr + 3 : adr + 7])
        return pos, yaw

    @property
    def target_pos(self) -> np.ndarray:
        return self.model.site_pos[self.target_site].copy()

    @property
    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    @property
    def tcp_xmat(self) -> np.ndarray:
        return self.data.site_xmat[self.tcp_site].reshape(3, 3).copy()

    # ---------------------------------------------------------------- control

    def set_arm_ctrl(self, q: np.ndarray) -> None:
        self.data.ctrl[:N_ARM_JOINTS] = q

    def set_gripper_ctrl(self, value: float) -> None:
        self.data.ctrl[N_ARM_JOINTS] = value

    def step(self, n: int = 1) -> None:
        """Step physics with gravity-compensation feedforward on the arm.

        The real Panda applies gravity compensation internally; without it,
        MuJoCo's integral-free position servos droop ~6 mm under load.
        """
        for _ in range(n):
            self.data.qfrc_applied[self.arm_dof_adr] = self.data.qfrc_bias[
                self.arm_dof_adr
            ]
            mujoco.mj_step(self.model, self.data)
            if self.step_hook is not None:
                self.step_hook(self)

    @property
    def dt(self) -> float:
        return self.model.opt.timestep

    # -------------------------------------------------------------- rendering

    def render(self, camera: str | None = None, size: int | None = None) -> np.ndarray:
        camera = camera or self.cfg.sim.obs_camera
        size = size or self.cfg.sim.render_size
        if size not in self._renderers:
            self._renderers[size] = mujoco.Renderer(self.model, size, size)
        r = self._renderers[size]
        r.update_scene(self.data, camera=camera)
        return r.render()

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    # -------------------------------------------- visual domain randomization

    def randomize_visuals(self, rng: np.random.Generator) -> None:
        """Perturb lighting and material tints (used for vision training data)."""
        self.model.light_pos[:] = self._default_light_pos + rng.uniform(
            -0.3, 0.3, self._default_light_pos.shape
        )
        scale = rng.uniform(0.6, 1.3, (len(self._default_light_diffuse), 1))
        self.model.light_diffuse[:] = np.clip(self._default_light_diffuse * scale, 0, 1)
        tint = rng.uniform(0.85, 1.15, self._default_mat_rgba.shape)
        tint[:, 3] = 1.0
        self.model.mat_rgba[:] = np.clip(self._default_mat_rgba * tint, 0, 1)

    def reset_visuals(self) -> None:
        self.model.light_pos[:] = self._default_light_pos
        self.model.light_diffuse[:] = self._default_light_diffuse
        self.model.mat_rgba[:] = self._default_mat_rgba
