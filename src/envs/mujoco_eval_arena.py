"""
MuJoCo Sim-to-Sim 跨域验证考场 (L0 只读基准考场)
内嵌轻量 12-DoF 双足机器人 MJCF 资产，零外部依赖即可在 MuJoCo 中执行真物理推演与随机推力抗扰测试 (Push Recovery)。
"""
import numpy as np
import mujoco
from typing import Dict, Optional
from .biped_spec import BipedRobotSpec

# 内嵌简化 12-DoF 双足 MJCF，保证开箱即用跑通真实 MuJoCo 动力学步进与接触碰撞
SIMPLE_BIPED_MJCF = """
<mujoco model="simple_biped_12dof">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <joint armature="0.01" damping="0.5" limited="true"/>
    <geom contype="1" conaffinity="1" condim="3" friction="1.0 0.005 0.0001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" rgba="0.8 0.9 0.9 1"/>
    <body name="pelvis" pos="0 0 0.78">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="8.0" diaginertia="0.08 0.08 0.06"/>
      <geom name="torso" type="box" size="0.10 0.14 0.12" rgba="0.2 0.6 0.9 1"/>
      <site name="imu_site" pos="0 0 0"/>
      <!-- 左腿 6-DoF -->
      <body name="l_hip_roll_link" pos="0 0.10 -0.10">
        <inertial pos="0 0 0" mass="0.8" diaginertia="0.002 0.002 0.002"/>
        <joint name="l_hip_yaw" type="hinge" axis="0 0 1" range="-0.6 0.6"/>
        <joint name="l_hip_roll" type="hinge" axis="1 0 0" range="-0.5 0.5"/>
        <joint name="l_hip_pitch" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.32" size="0.045"/>
        <body name="l_knee_link" pos="0 0 -0.32">
          <inertial pos="0 0 -0.15" mass="1.2" diaginertia="0.005 0.005 0.002"/>
          <joint name="l_knee" type="hinge" axis="0 1 0" range="0.0 2.0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.32" size="0.04"/>
          <body name="l_foot" pos="0 0 -0.32">
            <inertial pos="0.02 0 -0.02" mass="0.6" diaginertia="0.002 0.002 0.002"/>
            <joint name="l_ankle_pitch" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <joint name="l_ankle_roll" type="hinge" axis="1 0 0" range="-0.4 0.4"/>
            <geom name="l_foot_geom" type="box" pos="0.03 0 -0.02" size="0.09 0.045 0.02"/>
          </body>
        </body>
      </body>
      <!-- 右腿 6-DoF -->
      <body name="r_hip_roll_link" pos="0 -0.10 -0.10">
        <inertial pos="0 0 0" mass="0.8" diaginertia="0.002 0.002 0.002"/>
        <joint name="r_hip_yaw" type="hinge" axis="0 0 1" range="-0.6 0.6"/>
        <joint name="r_hip_roll" type="hinge" axis="1 0 0" range="-0.5 0.5"/>
        <joint name="r_hip_pitch" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.32" size="0.045"/>
        <body name="r_knee_link" pos="0 0 -0.32">
          <inertial pos="0 0 -0.15" mass="1.2" diaginertia="0.005 0.005 0.002"/>
          <joint name="r_knee" type="hinge" axis="0 1 0" range="0.0 2.0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.32" size="0.04"/>
          <body name="r_foot" pos="0 0 -0.32">
            <inertial pos="0.02 0 -0.02" mass="0.6" diaginertia="0.002 0.002 0.002"/>
            <joint name="r_ankle_pitch" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <joint name="r_ankle_roll" type="hinge" axis="1 0 0" range="-0.4 0.4"/>
            <geom name="r_foot_geom" type="box" pos="0.03 0 -0.02" size="0.09 0.045 0.02"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="l_hip_yaw" gear="40" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="l_hip_roll" gear="40" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="l_hip_pitch" gear="60" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="l_knee" gear="60" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="l_ankle_pitch" gear="30" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="l_ankle_roll" gear="20" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="r_hip_yaw" gear="40" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="r_hip_roll" gear="40" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="r_hip_pitch" gear="60" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="r_knee" gear="60" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="r_ankle_pitch" gear="30" ctrllimited="true" ctrlrange="-2 2"/>
    <motor joint="r_ankle_roll" gear="20" ctrllimited="true" ctrlrange="-2 2"/>
  </actuator>
</mujoco>
"""


class MuJoCoBipedArena:
    """用于 Sim-to-Sim 验证与推力抗扰评测的 MuJoCo 双足基准考场。"""

    def __init__(self, spec: Optional[BipedRobotSpec] = None, kp: float = 35.0, kd: float = 1.5):
        self.spec = spec or BipedRobotSpec()
        self.model = mujoco.MjModel.from_xml_string(SIMPLE_BIPED_MJCF)
        self.data = mujoco.MjData(self.model)
        self.kp = kp
        self.kd = kd
        self.decimation = max(1, int(round(self.spec.control_dt / self.spec.sim_dt)))
        self.step_count = 0
        self.last_action = np.zeros(self.spec.action_dim, dtype=np.float32)
        self.cmd_vel = np.array([0.5, 0.0, 0.0], dtype=np.float32)

    def reset(self, friction: float = 1.0, cmd_vel: Optional[np.ndarray] = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.model.geom_friction[0, 0] = float(friction)
        self.data.qpos[7 : 7 + self.spec.num_joints] = np.array(
            self.spec.default_joint_pos, dtype=np.float64
        )
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.last_action.fill(0.0)
        if cmd_vel is not None:
            self.cmd_vel = np.asarray(cmd_vel, dtype=np.float32)
        return self.get_student_obs()

    def apply_external_push(self, force_xy: np.ndarray) -> None:
        """向骨盆刚体施加随机外部瞬时推力 (Push Recovery 测试接口)。"""
        pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.data.xfrc_applied[pelvis_id, :2] = force_xy
        self.data.xfrc_applied[pelvis_id, 2:] = 0.0

    def clear_external_push(self) -> None:
        self.data.xfrc_applied[:] = 0.0

    def step(self, action: np.ndarray) -> Dict[str, object]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        mapped_action = action[self.spec.isaac_to_mujoco_joint_map]
        target_q = np.array(self.spec.default_joint_pos, dtype=np.float32) + 0.35 * mapped_action

        for _ in range(self.decimation):
            q = self.data.qpos[7 : 7 + self.spec.num_joints]
            dq = self.data.qvel[6 : 6 + self.spec.num_joints]
            tau = self.kp * (target_q - q) - self.kd * dq
            self.data.ctrl[:] = np.clip(tau / 30.0, -2.0, 2.0)
            mujoco.mj_step(self.model, self.data)

        self.last_action = action.copy()
        self.step_count += 1
        pelvis_height = float(self.data.qpos[2])
        fallen = pelvis_height < 0.42
        return {
            "obs": self.get_student_obs(),
            "pelvis_height": pelvis_height,
            "fallen": fallen,
            "lin_vel": self.data.qvel[:3].copy(),
        }

    def get_student_obs(self) -> np.ndarray:
        """组装严格零特权的 Student 真实传感器观测 (47 维)。"""
        ang_vel = self.data.qvel[3:6].astype(np.float32)
        quat = self.data.qpos[3:7]
        # 简化投影重力近似 (基于四元数旋转 [0, 0, -1])
        w, x, y, z = quat
        proj_grav = np.array(
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
            dtype=np.float32,
        ) * -1.0
        dof_pos = (
            self.data.qpos[7 : 7 + self.spec.num_joints].astype(np.float32)
            - np.array(self.spec.default_joint_pos, dtype=np.float32)
        )
        dof_vel = self.data.qvel[6 : 6 + self.spec.num_joints].astype(np.float32)
        phase = 2.0 * np.pi * (self.step_count * self.spec.control_dt) / 0.8
        gait_clock = np.array([np.sin(phase), np.cos(phase)], dtype=np.float32)
        obs = np.concatenate(
            [ang_vel, proj_grav, self.cmd_vel, dof_pos, dof_vel, self.last_action, gait_clock]
        )
        return obs.astype(np.float32)
