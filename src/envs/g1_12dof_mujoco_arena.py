"""
Unitree G1 12-DoF 同源资产 Sim-to-Sim 跨域验证考场
基于 unitree_rl_gym 官方 g1_12dof.xml / scene.xml，与 IsaacLab UrdfFileCfg (g1_12dof.urdf)
保持 100% 同一对物理模型、关节顺序 (preserve_order=True)、电机力矩限幅 (88/139/50 Nm)、
默认站立角、action_scale=0.25 与 PD 控制增益。
"""
from collections import deque
import os
from typing import Dict, List, Optional

import mujoco
import numpy as np

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "unitree_g1")
DEFAULT_G1_12DOF_XML = os.path.join(ASSETS_DIR, "scene.xml")

# Unitree G1 12-DoF 运动关节显式顺序（与 g1_12dof.xml actuator 及 IsaacLab preserve_order=True 严格对齐）
G1_12_JOINTS: List[str] = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

# 默认站立参考关节角
G1_12_DEFAULT_POS = np.array(
    [
        -0.10, 0.00, 0.00, 0.30, -0.20, 0.00,
        -0.10, 0.00, 0.00, 0.30, -0.20, 0.00,
    ],
    dtype=np.float32,
)

# 关节 PD 刚度 Kp [N*m/rad]（与 IsaacLab ImplicitActuatorCfg 完全一致）
G1_12_KP = np.array(
    [
        150.0, 150.0, 150.0, 200.0, 40.0, 40.0,
        150.0, 150.0, 150.0, 200.0, 40.0, 40.0,
    ],
    dtype=np.float32,
)

# 关节 PD 阻尼 Kd [N*m*s/rad]（与 IsaacLab ImplicitActuatorCfg 完全一致）
G1_12_KD = np.array(
    [
        4.0, 4.0, 4.0, 5.0, 2.0, 2.0,
        4.0, 4.0, 4.0, 5.0, 2.0, 2.0,
    ],
    dtype=np.float32,
)


def _quat_rotate_inverse(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """将世界系 3D 向量通过四元数共轭变换到机身局部坐标系 (w, x, y, z)。"""
    q_w = float(quat_wxyz[0])
    q_vec = quat_wxyz[1:4].astype(np.float64)
    v = vec.astype(np.float64)
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return (a - b + c).astype(np.float32)


class UnitreeG112DoFMuJoCoArena:
    """加载同源 Unitree G1 12-DoF MJCF 的 Sim-to-Sim 抗扰验证考场。"""

    def __init__(
        self,
        xml_path: str = DEFAULT_G1_12DOF_XML,
        sim_dt: float = 0.0025,
        decimation: int = 8,
        obs_mode: str = "student",
        gait_period: float = 0.8,
        action_scale: float = 0.25,
    ):
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"未找到 Unitree G1 12-DoF MJCF 模型文件: {xml_path}")
        if obs_mode not in ("student", "student_47", "student_47_hist4"):
            raise ValueError(f"不支持的观测模式: {obs_mode}，可选 'student' / 'student_47' / 'student_47_hist4'")

        self.obs_mode = obs_mode
        self.gait_period = float(gait_period)
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = float(sim_dt)
        self.data = mujoco.MjData(self.model)
        self.sim_dt = float(sim_dt)
        self.decimation = int(decimation)
        self.control_dt = self.sim_dt * self.decimation
        self.action_scale = float(action_scale)

        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        if self.pelvis_body_id < 0:
            raise RuntimeError("g1_12dof.xml 中未找到 pelvis body")
        self.base_pelvis_mass = float(self.model.body_mass[self.pelvis_body_id])

        # 精确映射 12 个运动关节的 qpos / dof / actuator 地址与物理力矩限幅 (88/139/50 Nm)
        self.mj_qpos_adr: List[int] = []
        self.mj_dof_adr: List[int] = []
        self.isaac_act_ids: List[int] = []
        self.act_torque_low = np.full(self.model.nu, -139.0, dtype=np.float64)
        self.act_torque_high = np.full(self.model.nu, 139.0, dtype=np.float64)

        jnt_to_act: Dict[int, int] = {}
        for act_id in range(self.model.nu):
            jnt_id = int(self.model.actuator_trnid[act_id, 0])
            jnt_to_act[jnt_id] = act_id
            if self.model.jnt_actfrclimited[jnt_id]:
                self.act_torque_low[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 0])
                self.act_torque_high[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 1])

        for name in G1_12_JOINTS:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jnt_id < 0 or jnt_id not in jnt_to_act:
                raise ValueError(f"G1 12-DoF MJCF 缺失关节或执行器: {name}")
            self.isaac_act_ids.append(jnt_to_act[jnt_id])
            self.mj_qpos_adr.append(int(self.model.jnt_qposadr[jnt_id]))
            self.mj_dof_adr.append(int(self.model.jnt_dofadr[jnt_id]))

        self.num_actions = len(G1_12_JOINTS)
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.last_torques = np.zeros(self.model.nu, dtype=np.float32)
        self.cmd_vel = np.array([0.4, 0.0, 0.0], dtype=np.float32)
        self.step_count = 0
        self.history_length = 4 if self.obs_mode == "student_47_hist4" else 1
        self._hist_buffers = [deque(maxlen=4) for _ in range(7)]

    def reset(
        self,
        friction: float = 1.0,
        payload_mass_kg: float = 0.0,
        cmd_vel: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        if self.floor_geom_id >= 0:
            self.model.geom_friction[self.floor_geom_id, 0] = float(friction)
            self.model.geom_priority[self.floor_geom_id] = 1  # 确保低摩擦域随机化完全生效
        self.model.body_mass[self.pelvis_body_id] = max(2.0, self.base_pelvis_mass + float(payload_mass_kg))

        self.data.qpos[2] = 0.785
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for i, adr in enumerate(self.mj_qpos_adr):
            self.data.qpos[adr] = float(G1_12_DEFAULT_POS[i])

        mujoco.mj_forward(self.model, self.data)
        self.last_action.fill(0.0)
        self.last_torques.fill(0.0)
        self.step_count = 0
        if cmd_vel is not None:
            self.cmd_vel = np.asarray(cmd_vel, dtype=np.float32)
        if self.obs_mode == "student_47_hist4":
            terms = self._compute_student_terms_47()
            for buf, term in zip(self._hist_buffers, terms):
                buf.clear()
                for _ in range(self.history_length):
                    buf.append(term.copy())
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        if self.obs_mode == "student_47_hist4":
            return self.get_student_obs_47_hist4()
        return self.get_student_obs_47()

    def _compute_student_terms_47(self) -> List[np.ndarray]:
        """按 IsaacLab StudentSensorPolicyCfg 顺序计算 7 个零特权观测项 (合计 47 维)。"""
        quat = self.data.qpos[3:7]
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

        q_12 = np.array([self.data.qpos[adr] for adr in self.mj_qpos_adr], dtype=np.float32)
        dq_12 = np.array([self.data.qvel[adr] for adr in self.mj_dof_adr], dtype=np.float32)
        q_rel = q_12 - G1_12_DEFAULT_POS

        phase = 2.0 * np.pi * ((self.step_count * self.control_dt) % self.gait_period) / self.gait_period
        gait_clock = np.array([np.sin(phase), np.cos(phase)], dtype=np.float32)

        return [
            ang_vel_body,
            proj_grav,
            self.cmd_vel.astype(np.float32),
            q_rel,
            dq_12,
            self.last_action.astype(np.float32),
            gait_clock,
        ]

    def get_student_obs_47(self) -> np.ndarray:
        """组装零特权 Student 真实传感器观测 (47 维：无 base_lin_vel，附带 2 维周期步态时钟)。"""
        return np.concatenate(self._compute_student_terms_47()).astype(np.float32)

    def get_student_obs_47_hist4(self) -> np.ndarray:
        """按 term-major [t-3, t-2, t-1, t] 展平组装 4 帧历史观测 (188 维)。"""
        return np.concatenate([np.concatenate(list(buf)) for buf in self._hist_buffers]).astype(np.float32)

    def apply_external_push(self, force_xy: np.ndarray) -> None:
        self.data.xfrc_applied[self.pelvis_body_id, :2] = force_xy
        self.data.xfrc_applied[self.pelvis_body_id, 2:] = 0.0

    def clear_external_push(self) -> None:
        self.data.xfrc_applied[:] = 0.0

    def step(self, action_12: np.ndarray) -> Dict[str, object]:
        action = np.clip(np.asarray(action_12, dtype=np.float32), -10.0, 10.0)
        target_q_12 = G1_12_DEFAULT_POS + self.action_scale * action

        for _ in range(self.decimation):
            ctrl = np.zeros(self.model.nu, dtype=np.float64)
            for i, (q_adr, dq_adr, act_id) in enumerate(
                zip(self.mj_qpos_adr, self.mj_dof_adr, self.isaac_act_ids)
            ):
                q = self.data.qpos[q_adr]
                dq = self.data.qvel[dq_adr]
                ctrl[act_id] = G1_12_KP[i] * (target_q_12[i] - q) - G1_12_KD[i] * dq
            ctrl = np.clip(ctrl, self.act_torque_low, self.act_torque_high)
            self.data.ctrl[:] = ctrl
            mujoco.mj_step(self.model, self.data)

        cur_torques = self.data.ctrl.astype(np.float32).copy()
        torque_diff = float(np.linalg.norm(cur_torques - self.last_torques))
        self.last_torques = cur_torques
        self.last_action = action.copy()
        self.step_count += 1
        if self.obs_mode == "student_47_hist4":
            terms = self._compute_student_terms_47()
            for buf, term in zip(self._hist_buffers, terms):
                buf.append(term.copy())

        quat = self.data.qpos[3:7]
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        pelvis_height = float(self.data.qpos[2])
        fallen = bool(pelvis_height < 0.45 or proj_grav[2] > -0.5)
        lin_vel_body = _quat_rotate_inverse(quat, self.data.qvel[:3])
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)

        return {
            "obs": self.get_obs(),
            "pelvis_height": pelvis_height,
            "fallen": fallen,
            "lin_vel": lin_vel_body,
            "ang_vel": ang_vel_body,
            "torque_diff": torque_diff,
        }
