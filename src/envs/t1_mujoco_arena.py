"""
Booster T1 官方 MJCF Sim-to-Sim 跨域验证考场
基于 BoosterRobotics/booster_gym 官方 T1_locomotion.xml（12-DoF 下肢运动构型），
严格对齐 IsaacLab UrdfFileCfg (T1_locomotion.urdf) 的 12 关节显式顺序、
47 维零特权真实传感器观测 (obs_mode="student") 与 PD 控制增益。
"""
import os
from collections import deque
import mujoco
import numpy as np
from typing import Dict, List, Optional

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "booster_t1")
DEFAULT_T1_XML = os.path.join(ASSETS_DIR, "T1_locomotion.xml")

# Booster T1 12-DoF 运动关节显式顺序（与 T1_locomotion.xml 执行器顺序及 IsaacLab preserve_order=True 严格对齐）
T1_12_JOINTS: List[str] = [
    "Left_Hip_Pitch",
    "Left_Hip_Roll",
    "Left_Hip_Yaw",
    "Left_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Hip_Pitch",
    "Right_Hip_Roll",
    "Right_Hip_Yaw",
    "Right_Knee_Pitch",
    "Right_Ankle_Pitch",
    "Right_Ankle_Roll",
]

# 默认站立参考关节角（对齐 booster_gym/envs/T1.yaml）
T1_12_DEFAULT_POS = np.array(
    [
        -0.20, 0.00, 0.00, 0.40, -0.25, 0.00,
        -0.20, 0.00, 0.00, 0.40, -0.25, 0.00,
    ],
    dtype=np.float32,
)

# 关节 PD 刚度 Kp [N*m/rad]（对齐 booster_gym/envs/T1.yaml: Hip=200, Knee=200, Ankle=50）
T1_12_KP = np.array(
    [
        200.0, 200.0, 200.0, 200.0, 50.0, 50.0,
        200.0, 200.0, 200.0, 200.0, 50.0, 50.0,
    ],
    dtype=np.float32,
)

# 关节 PD 阻尼 Kd [N*m*s/rad]（对齐 booster_gym/envs/T1.yaml: Hip=5, Knee=5, Ankle=1）
T1_12_KD = np.array(
    [
        5.0, 5.0, 5.0, 5.0, 1.0, 1.0,
        5.0, 5.0, 5.0, 5.0, 1.0, 1.0,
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


class BoosterT1MuJoCoArena:
    """加载官方 Booster T1 MJCF 的 Sim-to-Sim 抗扰验证考场。"""

    def __init__(
        self,
        xml_path: str = DEFAULT_T1_XML,
        sim_dt: float = 0.0025,
        decimation: int = 8,
        obs_mode: str = "student",
        gait_period: float = 0.8,
        action_scale: float = 0.5,
    ):
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"未找到官方 Booster T1 MJCF 模型文件: {xml_path}")
        if obs_mode not in ("student", "student_47", "student_47_hist4", "teacher"):
            raise ValueError(f"不支持的观测模式: {obs_mode}，可选 'student' / 'student_47' / 'student_47_hist4' / 'teacher'")

        self.obs_mode = obs_mode
        self.gait_period = float(gait_period)
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = float(sim_dt)
        self.data = mujoco.MjData(self.model)
        self.sim_dt = float(sim_dt)
        self.decimation = int(decimation)
        self.control_dt = self.sim_dt * self.decimation
        self.action_scale = float(action_scale)

        # 补齐转子等效转动惯量 armature 与微小阻尼，防止轻质踝部十字连杆在显式 PD 下出现数值发散或 QACC 警告
        for jnt_id in range(1, self.model.njnt):
            dof_adr = int(self.model.jnt_dofadr[jnt_id])
            if float(self.model.dof_armature[dof_adr]) <= 0.0:
                self.model.dof_armature[dof_adr] = 0.01
            self.model.dof_damping[dof_adr] = max(float(self.model.dof_damping[dof_adr]), 0.05)

        # 查找地面 geom 与躯干/足端 body ID（T1_locomotion.xml 中地面名为 ground，躯干名为 Trunk）
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        if self.floor_geom_id < 0:
            self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        self.trunk_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Trunk")
        if self.trunk_body_id < 0:
            raise ValueError("T1 MJCF 中未找到根刚体 'Trunk'")
        self.pelvis_body_id = self.trunk_body_id  # 兼容通用评估脚本字段名
        self.left_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_foot_link")
        self.right_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_foot_link")
        self.base_trunk_mass = float(self.model.body_mass[self.trunk_body_id])

        # 构建关节 <-> MuJoCo qpos/dof/actuator 精确映射与物理力矩限幅
        self.mj_qpos_adr: List[int] = []
        self.mj_dof_adr: List[int] = []
        self.mj_jnt_to_act: Dict[int, int] = {}
        self.act_torque_low = np.full(self.model.nu, -100.0, dtype=np.float64)
        self.act_torque_high = np.full(self.model.nu, 100.0, dtype=np.float64)

        for act_id in range(self.model.nu):
            jnt_id = int(self.model.actuator_trnid[act_id, 0])
            self.mj_jnt_to_act[jnt_id] = act_id
            low, high = -100.0, 100.0
            if self.model.actuator_ctrllimited[act_id]:
                low = max(low, float(self.model.actuator_ctrlrange[act_id, 0]))
                high = min(high, float(self.model.actuator_ctrlrange[act_id, 1]))
            if self.model.jnt_actfrclimited[jnt_id]:
                low = max(low, float(self.model.jnt_actfrcrange[jnt_id, 0]))
                high = min(high, float(self.model.jnt_actfrcrange[jnt_id, 1]))
            self.act_torque_low[act_id] = low
            self.act_torque_high[act_id] = high

        self.isaac_jnt_ids: List[int] = []
        self.isaac_act_ids: List[int] = []
        mapped_jnt_set = set()
        for name in T1_12_JOINTS:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jnt_id < 0:
                raise ValueError(f"T1 MJCF 缺失关节: {name}")
            if jnt_id not in self.mj_jnt_to_act:
                raise ValueError(f"T1 MJCF 关节缺少对应执行器: {name}")
            self.isaac_jnt_ids.append(jnt_id)
            self.isaac_act_ids.append(self.mj_jnt_to_act[jnt_id])
            self.mj_qpos_adr.append(int(self.model.jnt_qposadr[jnt_id]))
            self.mj_dof_adr.append(int(self.model.jnt_dofadr[jnt_id]))
            mapped_jnt_set.add(jnt_id)

        # 预留：若未来加载 T1_serial.xml (23-DoF) 时，将未控上肢/头部关节锁定在 0.0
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

        self.num_actions = len(T1_12_JOINTS)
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
        """复位仿真状态并应用地面摩擦系数与躯干附加负载质量随机化。"""
        mujoco.mj_resetData(self.model, self.data)
        if self.floor_geom_id >= 0:
            self.model.geom_friction[self.floor_geom_id, 0] = float(friction)
            self.model.geom_condim[self.floor_geom_id] = 3  # 覆盖官方 XML 默认 condim="1" 无摩擦设置，确保切向摩擦力生效
            self.model.geom_priority[self.floor_geom_id] = 1  # 覆盖足端默认 1.0 摩擦，确保低摩擦 DR 生效
        self.model.body_mass[self.trunk_body_id] = max(1.0, self.base_trunk_mass + float(payload_mass_kg))

        # 复位初始位姿与默认关节角（Trunk 高度 0.70m，对齐 T1_locomotion.xml）
        self.data.qpos[2] = 0.70
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for i, adr in enumerate(self.mj_qpos_adr):
            self.data.qpos[adr] = float(T1_12_DEFAULT_POS[i])
        for q_adr, _, _ in self.extra_joints:
            self.data.qpos[q_adr] = 0.0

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
        """按配置的观测模式返回策略输入观测向量。"""
        if self.obs_mode == "student_47_hist4":
            return self.get_student_obs_47_hist4()
        if self.obs_mode in ("student", "student_47"):
            return self.get_student_obs_47()
        return self.get_teacher_base_obs_50()

    def _compute_student_terms_47(self) -> List[np.ndarray]:
        """按 IsaacLab StudentSensorPolicyCfg 顺序计算 7 个零特权观测项 (合计 47 维)。"""
        quat = self.data.qpos[3:7]
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

        q_12 = np.array([self.data.qpos[adr] for adr in self.mj_qpos_adr], dtype=np.float32)
        dq_12 = np.array([self.data.qvel[adr] for adr in self.mj_dof_adr], dtype=np.float32)
        q_rel = q_12 - T1_12_DEFAULT_POS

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
        """组装零特权 Student 真实传感器观测 (47 维: 无 base_lin_vel，含 2 维周期步态时钟)。"""
        return np.concatenate(self._compute_student_terms_47()).astype(np.float32)

    def get_student_obs_47_hist4(self) -> np.ndarray:
        """按 term-major [t-3, t-2, t-1, t] 展平组装 4 帧历史观测 (188 维)。"""
        return np.concatenate([np.concatenate(list(buf)) for buf in self._hist_buffers]).astype(np.float32)

    def get_teacher_base_obs_50(self) -> np.ndarray:
        """组装含真值线速度的 50 维基础观测（仅供诊断对比）。"""
        quat = self.data.qpos[3:7]
        lin_vel_body = _quat_rotate_inverse(quat, self.data.qvel[:3])
        return np.concatenate([lin_vel_body, self.get_student_obs_47()]).astype(np.float32)

    def apply_external_push(self, force_xy: np.ndarray) -> None:
        """向 Trunk 施加水平外推力 (N)。"""
        self.data.xfrc_applied[self.trunk_body_id, :2] = force_xy
        self.data.xfrc_applied[self.trunk_body_id, 2:] = 0.0

    def clear_external_push(self) -> None:
        """清除外部推力。"""
        self.data.xfrc_applied[:] = 0.0

    def step(self, action_12: np.ndarray) -> Dict[str, object]:
        """执行一个策略控制周期（包含 decimation 次物理子步与力矩限幅）。"""
        action = np.clip(np.asarray(action_12, dtype=np.float32), -10.0, 10.0)
        if action.shape[0] != self.num_actions:
            raise ValueError(f"动作维度不匹配: 期望 {self.num_actions}, 实际 {action.shape[0]}")
        target_q_12 = T1_12_DEFAULT_POS + self.action_scale * action

        for _ in range(self.decimation):
            ctrl = np.zeros(self.model.nu, dtype=np.float64)
            for i, (q_adr, dq_adr, act_id) in enumerate(
                zip(self.mj_qpos_adr, self.mj_dof_adr, self.isaac_act_ids)
            ):
                q = self.data.qpos[q_adr]
                dq = self.data.qvel[dq_adr]
                ctrl[act_id] = T1_12_KP[i] * (target_q_12[i] - q) - T1_12_KD[i] * dq
            for q_adr, dq_adr, act_id in self.extra_joints:
                ctrl[act_id] = 40.0 * (0.0 - self.data.qpos[q_adr]) - 2.0 * self.data.qvel[dq_adr]

            # 严格按 actuator_ctrlrange / jnt_actfrcrange 物理力矩上限限幅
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
        trunk_height = float(self.data.qpos[2])
        # 躯干投影重力 z > -0.5（倾斜 > 60°）或 Trunk 高度 < 0.42m 判定跌倒
        fallen = bool(trunk_height < 0.42 or proj_grav[2] > -0.5)
        lin_vel_body = _quat_rotate_inverse(quat, self.data.qvel[:3])
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)

        return {
            "obs": self.get_obs(),
            "pelvis_height": trunk_height,
            "trunk_height": trunk_height,
            "fallen": fallen,
            "lin_vel": lin_vel_body,
            "ang_vel": ang_vel_body,
            "torque_diff": torque_diff,
        }