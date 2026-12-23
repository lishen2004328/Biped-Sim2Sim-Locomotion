"""
Unitree G1 官方 MJCF Sim-to-Sim 跨域验证考场 (L0 基准考场扩展)
基于 unitree_rl_gym 官方 g1_29dof_with_hand.xml，严格对齐 Isaac-Velocity-Flat-G1-v0 的
123 维观测顺序、37 维 PhysX 关节排序 (isaac_to_mujoco_joint_map) 与 PD 控制增益。
"""
from collections import deque
import os
import mujoco
import numpy as np
from typing import Dict, List, Optional

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "unitree_g1")
DEFAULT_G1_XML = os.path.join(ASSETS_DIR, "g1_29dof_with_hand.xml")

# 来自 IsaacLab Isaac-Velocity-Flat-G1-v0 (G1_MINIMAL_CFG) 实测提取的 37 关节顺序
ISAAC_G1_37_JOINTS: List[str] = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "torso_joint",
    "left_hip_roll_joint", "right_hip_roll_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_elbow_pitch_joint", "right_elbow_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_elbow_roll_joint", "right_elbow_roll_joint",
    "left_five_joint", "left_three_joint", "left_zero_joint",
    "right_five_joint", "right_three_joint", "right_zero_joint",
    "left_six_joint", "left_four_joint", "left_one_joint",
    "right_six_joint", "right_four_joint", "right_one_joint",
    "left_two_joint", "right_two_joint",
]

ISAAC_G1_37_DEFAULT_POS = np.array(
    [
        -0.2, -0.2, 0.0, 0.0, 0.0, 0.35, 0.35, 0.0, 0.0, 0.16, -0.16,
        0.42, 0.42, 0.0, 0.0, -0.23, -0.23, 0.87, 0.87, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        -1.0, 0.52, -0.52,
    ],
    dtype=np.float32,
)

ISAAC_G1_37_KP = np.array(
    [
        200.0, 200.0, 200.0, 150.0, 150.0, 40.0, 40.0, 150.0, 150.0, 40.0, 40.0,
        200.0, 200.0, 40.0, 40.0, 20.0, 20.0, 40.0, 40.0, 20.0, 20.0, 40.0,
        40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0,
        40.0, 40.0, 40.0,
    ],
    dtype=np.float32,
)

ISAAC_G1_37_KD = np.array(
    [
        5.0, 5.0, 5.0, 5.0, 5.0, 10.0, 10.0, 5.0, 5.0, 10.0, 10.0,
        5.0, 5.0, 10.0, 10.0, 2.0, 2.0, 10.0, 10.0, 2.0, 2.0, 10.0,
        10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0,
        10.0, 10.0, 10.0,
    ],
    dtype=np.float32,
)

# 初代 37-DoF USD 关节名 -> 官方量产版 g1_29dof_with_hand.xml 关节名显式映射
ISAAC37_TO_MJ_NAME: Dict[str, str] = {
    "torso_joint": "waist_yaw_joint",
    "left_elbow_pitch_joint": "left_elbow_joint",
    "right_elbow_pitch_joint": "right_elbow_joint",
    "left_elbow_roll_joint": "left_wrist_roll_joint",
    "right_elbow_roll_joint": "right_wrist_roll_joint",
    "left_zero_joint": "left_hand_thumb_0_joint",
    "left_one_joint": "left_hand_thumb_1_joint",
    "left_two_joint": "left_hand_thumb_2_joint",
    "left_three_joint": "left_hand_index_0_joint",
    "left_four_joint": "left_hand_index_1_joint",
    "left_five_joint": "left_hand_middle_0_joint",
    "left_six_joint": "left_hand_middle_1_joint",
    "right_zero_joint": "right_hand_thumb_0_joint",
    "right_one_joint": "right_hand_thumb_1_joint",
    "right_two_joint": "right_hand_thumb_2_joint",
    "right_three_joint": "right_hand_index_0_joint",
    "right_four_joint": "right_hand_index_1_joint",
    "right_five_joint": "right_hand_middle_0_joint",
    "right_six_joint": "right_hand_middle_1_joint",
}


def _quat_rotate_inverse(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """将世界系 3D 向量通过四元数共轭变换到机身局部坐标系 (w, x, y, z)。"""
    q_w = float(quat_wxyz[0])
    q_vec = quat_wxyz[1:4].astype(np.float64)
    v = vec.astype(np.float64)
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return (a - b + c).astype(np.float32)


class UnitreeG1MuJoCoArena:
    """加载官方 Unitree G1 MJCF 的 Sim-to-Sim 抗扰验证考场。"""

    def __init__(
        self,
        xml_path: str = DEFAULT_G1_XML,
        sim_dt: float = 0.0025,
        decimation: int = 8,
        obs_mode: str = "isaac_123",
        gait_period: float = 0.8,
    ):
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"未找到官方 G1 MJCF 模型文件: {xml_path}")
        self.obs_mode = obs_mode
        self.gait_period = float(gait_period)
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = float(sim_dt)
        self.data = mujoco.MjData(self.model)
        self.sim_dt = float(sim_dt)
        self.decimation = int(decimation)
        self.control_dt = self.sim_dt * self.decimation
        self.action_scale = 0.5  # 对齐 env.yaml: actions.joint_pos.scale = 0.5

        # 对齐 unitree.py (G1_CFG) 补齐转子等效转动惯量 armature 与微小阻尼，防止轻质指节显式 PD 数值发散
        for jnt_id in range(1, self.model.njnt):
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id) or ""
            dof_adr = int(self.model.jnt_dofadr[jnt_id])
            is_finger = "_hand_" in jname
            self.model.dof_armature[dof_adr] = 0.005 if is_finger else 0.01
            self.model.dof_damping[dof_adr] = max(float(self.model.dof_damping[dof_adr]), 0.05)

        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.base_torso_mass = float(self.model.body_mass[self.torso_body_id])

        # 构建 PhysX 37 关节 <-> MuJoCo qpos/dof/actuator 的精确地址与力矩限幅映射
        self.mj_qpos_adr: List[int] = []
        self.mj_dof_adr: List[int] = []
        self.mj_jnt_to_act: Dict[int, int] = {}
        self.act_torque_low = np.full(self.model.nu, -300.0, dtype=np.float64)
        self.act_torque_high = np.full(self.model.nu, 300.0, dtype=np.float64)
        for act_id in range(self.model.nu):
            jnt_id = int(self.model.actuator_trnid[act_id, 0])
            self.mj_jnt_to_act[jnt_id] = act_id
            if self.model.jnt_actfrclimited[jnt_id]:
                self.act_torque_low[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 0])
                self.act_torque_high[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 1])

        self.isaac_jnt_ids: List[int] = []
        self.isaac_act_ids: List[int] = []
        mapped_jnt_set = set()
        for name in ISAAC_G1_37_JOINTS:
            mj_name = ISAAC37_TO_MJ_NAME.get(name, name)
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, mj_name)
            if jnt_id < 0:
                raise ValueError(f"G1 MJCF 缺失映射关节: {name} -> {mj_name}")
            self.isaac_jnt_ids.append(jnt_id)
            self.isaac_act_ids.append(self.mj_jnt_to_act[jnt_id])
            self.mj_qpos_adr.append(int(self.model.jnt_qposadr[jnt_id]))
            self.mj_dof_adr.append(int(self.model.jnt_dofadr[jnt_id]))
            mapped_jnt_set.add(jnt_id)

        # 未出现在 37-DoF 中的量产新增腕/腰辅助关节（锁定于 0.0）
        self.extra_joints = []
        for jnt_id in range(1, self.model.njnt):
            if jnt_id not in mapped_jnt_set and jnt_id in self.mj_jnt_to_act:
                self.extra_joints.append(
                    (
                        int(self.model.jnt_qposadr[jnt_id]),
                        int(self.model.jnt_dofadr[jnt_id]),
                        self.mj_jnt_to_act[jnt_id],
                    )
                )

        self.last_action = np.zeros(37, dtype=np.float32)
        self.last_torques = np.zeros(self.model.nu, dtype=np.float32)
        self.cmd_vel = np.array([0.4, 0.0, 0.0], dtype=np.float32)
        self.step_count = 0
        self.history_length = 4 if self.obs_mode == "student_122_hist4" else 1
        # 与 IsaacLab ObservationManager (flatten_history_dim=True) 严格对齐的 7 个 term 历史队列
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
            self.model.geom_priority[self.floor_geom_id] = 1  # 覆盖足端默认 1.0 摩擦，确保低摩擦 DR 生效
        self.model.body_mass[self.torso_body_id] = max(1.0, self.base_torso_mass + float(payload_mass_kg))

        # 复位初始位姿与默认关节角
        self.data.qpos[2] = 0.78
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for i, adr in enumerate(self.mj_qpos_adr):
            self.data.qpos[adr] = float(ISAAC_G1_37_DEFAULT_POS[i])
        for q_adr, _, _ in self.extra_joints:
            self.data.qpos[q_adr] = 0.0

        mujoco.mj_forward(self.model, self.data)
        self.last_action.fill(0.0)
        self.last_torques.fill(0.0)
        self.step_count = 0
        if cmd_vel is not None:
            self.cmd_vel = np.asarray(cmd_vel, dtype=np.float32)
        if self.obs_mode == "student_122_hist4":
            terms = self._compute_student_terms_122()
            for buf, term in zip(self._hist_buffers, terms):
                buf.clear()
                for _ in range(self.history_length):
                    buf.append(term.copy())
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        if self.obs_mode == "student_122_hist4":
            return self.get_student_obs_122_hist4()
        if self.obs_mode == "student_122":
            return self.get_student_obs_122()
        return self.get_obs_123()

    def _compute_student_terms_122(self) -> List[np.ndarray]:
        """按 IsaacLab StudentSensorPolicyCfg 顺序计算 7 个零特权观测项 (合计 122 维)。"""
        quat = self.data.qpos[3:7]
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

        q_37 = np.array([self.data.qpos[adr] for adr in self.mj_qpos_adr], dtype=np.float32)
        dq_37 = np.array([self.data.qvel[adr] for adr in self.mj_dof_adr], dtype=np.float32)
        q_rel = q_37 - ISAAC_G1_37_DEFAULT_POS

        phase = 2.0 * np.pi * ((self.step_count * self.control_dt) % self.gait_period) / self.gait_period
        gait_clock = np.array([np.sin(phase), np.cos(phase)], dtype=np.float32)

        return [
            ang_vel_body,
            proj_grav,
            self.cmd_vel.astype(np.float32),
            q_rel,
            dq_37,
            self.last_action.astype(np.float32),
            gait_clock,
        ]

    def get_student_obs_122(self) -> np.ndarray:
        """组装零特权 Student 传感器观测 (122 维: 无 base_lin_vel，附带 2 维周期步态时钟)。"""
        return np.concatenate(self._compute_student_terms_122()).astype(np.float32)

    def get_student_obs_122_hist4(self) -> np.ndarray:
        """按 term-major [t-3, t-2, t-1, t] 展平组装 4 帧历史观测 (488 维)。"""
        return np.concatenate([np.concatenate(list(buf)) for buf in self._hist_buffers]).astype(np.float32)

    def apply_external_push(self, force_xy: np.ndarray) -> None:
        self.data.xfrc_applied[self.torso_body_id, :2] = force_xy
        self.data.xfrc_applied[self.torso_body_id, 2:] = 0.0

    def clear_external_push(self) -> None:
        self.data.xfrc_applied[:] = 0.0

    def get_obs_123(self) -> np.ndarray:
        """严格对齐 env.yaml 组装 123 维策略输入观测。"""
        quat = self.data.qpos[3:7]
        lin_vel_body = _quat_rotate_inverse(quat, self.data.qvel[:3])
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

        q_37 = np.array([self.data.qpos[adr] for adr in self.mj_qpos_adr], dtype=np.float32)
        dq_37 = np.array([self.data.qvel[adr] for adr in self.mj_dof_adr], dtype=np.float32)
        q_rel = q_37 - ISAAC_G1_37_DEFAULT_POS

        return np.concatenate(
            [lin_vel_body, ang_vel_body, proj_grav, self.cmd_vel, q_rel, dq_37, self.last_action]
        ).astype(np.float32)

    def step(self, action_37: np.ndarray) -> Dict[str, object]:
        action = np.clip(np.asarray(action_37, dtype=np.float32), -10.0, 10.0)
        target_q_37 = ISAAC_G1_37_DEFAULT_POS + self.action_scale * action

        for _ in range(self.decimation):
            ctrl = np.zeros(self.model.nu, dtype=np.float64)
            for i, (q_adr, dq_adr, act_id) in enumerate(
                zip(self.mj_qpos_adr, self.mj_dof_adr, self.isaac_act_ids)
            ):
                q = self.data.qpos[q_adr]
                dq = self.data.qvel[dq_adr]
                tau = ISAAC_G1_37_KP[i] * (target_q_37[i] - q) - ISAAC_G1_37_KD[i] * dq
                ctrl[act_id] = tau
            for q_adr, dq_adr, act_id in self.extra_joints:
                ctrl[act_id] = 150.0 * (0.0 - self.data.qpos[q_adr]) - 5.0 * self.data.qvel[dq_adr]

            # 按模型原生 jnt_actfrcrange 物理力矩上限进行限幅
            ctrl = np.clip(ctrl, self.act_torque_low, self.act_torque_high)
            self.data.ctrl[:] = ctrl
            mujoco.mj_step(self.model, self.data)

        cur_torques = self.data.ctrl.astype(np.float32).copy()
        torque_diff = float(np.linalg.norm(cur_torques - self.last_torques))
        self.last_torques = cur_torques
        self.last_action = action.copy()
        self.step_count += 1
        if self.obs_mode == "student_122_hist4":
            terms = self._compute_student_terms_122()
            for buf, term in zip(self._hist_buffers, terms):
                buf.append(term.copy())

        quat = self.data.qpos[3:7]
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        pelvis_height = float(self.data.qpos[2])
        # 躯干投影重力 z > -0.5（约倾斜 > 60°）或骨盆高度 < 0.45m 判定跌倒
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
