"""MuJoCo environment for a reach task on the SO-ARM100 (MuJoCo Menagerie model)."""
import pathlib

import mujoco
import numpy as np

from .fk import ChainFK

ASSETS = pathlib.Path(__file__).resolve().parent.parent / "assets"
ARM_JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
EE_BODY = "Fixed_Jaw"
CONTROL_HZ = 20
EPISODE_STEPS = 80  # 4 s
MOTION_STEPS = 60


class ReachEnv:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(ASSETS / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        self.ee = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)
        self.substeps = round(1.0 / (CONTROL_HZ * self.m.opt.timestep))
        self.q_lo, self.q_hi = self.m.jnt_range[:5].T.copy()
        key = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.home_full = self.m.key_qpos[key].copy()
        self.home = self.home_full[:5].copy()
        self.fk = ChainFK(self.m, EE_BODY, ARM_JOINTS)

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.home_full
        self.d.ctrl[:5] = self.home
        self.d.ctrl[5] = self.home_full[5]
        mujoco.mj_forward(self.m, self.d)
        for _ in range(self.substeps * 5):  # settle under gravity
            mujoco.mj_step(self.m, self.d)

    def observe(self):
        return dict(
            q=self.d.qpos[:5].copy(),
            ee_pos=self.d.xpos[self.ee].copy(),
            ee_quat=self.d.xquat[self.ee].copy(),  # MuJoCo order: w, x, y, z
        )

    def step(self, q_target):
        self.d.ctrl[:5] = np.clip(q_target, self.q_lo, self.q_hi)
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
