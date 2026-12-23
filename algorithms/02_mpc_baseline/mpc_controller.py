"""
Unitree G1 (43-DoF MJCF) 滚动时域 LIPM/SRBD + OSQP QP-MPC 基线控制器。

架构说明：
1. 状态估计：基于骨盆自由关节状态、投影重力向量与 MuJoCo mj_jacSite 提取 Yaw 对齐局部水平系下的质心位置、速度、
   CoM 相对支撑多边形偏移与躯干姿态；
2. 步态调度与落足点规划：快速动态交替步态调度，结合 Raibert + Capture Point (捕获点) 启发式规划抗扰落足点；
3. 滚动时域 QP-MPC：以 12 维单刚体动力学 (SRBD) 为预测模型，使用 OSQP 在 50Hz 下实时求解最优地面反作用力/力矩 (GRW)，
   物理约束严格对齐 G1 踝关节实际 PD 力矩上限与线性化摩擦锥；
4. 雅可比力矩/运动学映射：利用 MuJoCo mj_jacBodyCom 与 mj_jacSite 提取支撑腿雅可比（增量 GRW 耦合底层 PD）
   与摆动腿水平落足点 DLS 逆运动学（解耦抬脚包络，防止重复抬腿导致未着地切换），映射至 37 维动作空间；
5. 异常兜底：当 QP 不可解、求解失败或出现非有限值时，自动回退至姿态稳定 PD 控制器，保障零 NaN 安全运行。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np
import osqp
from scipy import sparse

from src.envs.g1_mujoco_arena import (
    ISAAC_G1_37_DEFAULT_POS,
    ISAAC_G1_37_JOINTS,
    ISAAC_G1_37_KP,
    UnitreeG1MuJoCoArena,
)


def _quat_to_euler_xyz(q_wxyz: np.ndarray) -> Tuple[float, float, float]:
    """将 (w, x, y, z) 四元数转换为 ZYX 顺序对应的 (roll, pitch, yaw) 欧拉角。"""
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = float(np.arctan2(sinr_cosp, cosr_cosp))

    sinp = 2.0 * (w * y - z * x)
    sinp = float(np.clip(sinp, -1.0, 1.0))
    pitch = float(np.arcsin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


def _rot_z(yaw: float) -> np.ndarray:
    """构造绕世界系 Z 轴旋转的 3x3 旋转矩阵。"""
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _skew(v: np.ndarray) -> np.ndarray:
    """构造三维向量的反对称叉乘矩阵 [v]_x。"""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


@dataclass
class MPCConfig:
    """QP-MPC 控制器超参数配置（全中文语义参数表）。"""

    horizon: int = 5                  # 滚动预测时域步数 N (5x0.04s=0.20s)
    dt_mpc: float = 0.04              # 预测网格离散步长 (s)
    control_dt: float = 0.02          # 外部控制周期 (50Hz)
    gait_period: float = 0.48         # 双足动态步态周期 (s)
    double_support_ratio: float = 0.28  # 每半步中双足过渡支撑比例
    swing_height: float = 0.032       # 摆动腿净抬脚高度参考 (m)
    target_com_height: float = 0.686  # 目标质心高度 (m)
    friction_mu: float = 0.55         # 线性化摩擦锥保守系数
    fz_min: float = 15.0              # 支撑足最小法向力 (N)
    fz_max: float = 480.0             # 支撑足最大法向力 (N)
    tau_ankle_roll_max: float = 5.0   # 踝横滚力矩约束上限 (Nm)
    tau_ankle_pitch_max: float = 12.0 # 踝俯仰力矩约束上限 (Nm)
    tau_yaw_max: float = 3.0          # 足端绕Z轴扭转力矩上限 (Nm)
    cp_gain: float = 0.72             # Capture Point 捕获点落足点反馈增益
    raibert_gain: float = 0.52        # Raibert 前馈速度项比例
    torque_scale: float = 0.28        # 增量 GRW 映射到关节 PD 目标的缩放因子
    ik_damping: float = 0.06          # 摆动腿阻尼最小二乘逆运动学正则系数
    ik_gain: float = 0.85             # 摆动腿水平雅可比落足点跟踪增益
    stand_vel_thresh: float = 0.04    # 原地踏步/站立切换速度阈值


class G1QPMPCController:
    """
    面向 Unitree G1 的 LIPM/SRBD + OSQP 滚动时域 QP-MPC 控制器。

    直接对接 UnitreeG1MuJoCoArena (43-DoF MJCF, 50Hz 控制, 37 维动作空间)，
    同时保留显式状态、雅可比与 QP 求解耗时统计信息。
    """

    def __init__(self, arena: UnitreeG1MuJoCoArena, config: Optional[MPCConfig] = None):
        self.arena = arena
        self.cfg = config or MPCConfig(control_dt=arena.control_dt)
        self.model = arena.model
        self.data = arena.data

        self.mass = float(mujoco.mj_getTotalmass(self.model))
        self.gravity = 9.81
        self.inertia_body = np.diag([1.85, 1.65, 0.45]).astype(np.float64)
        self.inertia_inv = np.linalg.inv(self.inertia_body)

        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.left_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.imu_pelvis_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis")

        self.name_to_isaac_idx: Dict[str, int] = {n: i for i, n in enumerate(ISAAC_G1_37_JOINTS)}
        self.left_leg_names = [
            "left_hip_pitch_joint",
            "left_hip_roll_joint",
            "left_hip_yaw_joint",
            "left_knee_joint",
            "left_ankle_pitch_joint",
            "left_ankle_roll_joint",
        ]
        self.right_leg_names = [
            "right_hip_pitch_joint",
            "right_hip_roll_joint",
            "right_hip_yaw_joint",
            "right_knee_joint",
            "right_ankle_pitch_joint",
            "right_ankle_roll_joint",
        ]
        self.left_leg_isaac_idx = [self.name_to_isaac_idx[n] for n in self.left_leg_names]
        self.right_leg_isaac_idx = [self.name_to_isaac_idx[n] for n in self.right_leg_names]
        self.left_leg_dof_idx = [arena.mj_dof_adr[i] for i in self.left_leg_isaac_idx]
        self.right_leg_dof_idx = [arena.mj_dof_adr[i] for i in self.right_leg_isaac_idx]

        nv = self.model.nv
        self._jacp_l = np.zeros((3, nv), dtype=np.float64)
        self._jacr_l = np.zeros((3, nv), dtype=np.float64)
        self._jacp_r = np.zeros((3, nv), dtype=np.float64)
        self._jacr_r = np.zeros((3, nv), dtype=np.float64)
        self._jacp_site = np.zeros((3, nv), dtype=np.float64)
        self._jacr_site = np.zeros((3, nv), dtype=np.float64)

        self.nx = 12
        self.nu = 12
        self.N = int(self.cfg.horizon)
        self.n_vars = self.nu * self.N
        self._setup_osqp_workspace()

        self.step_idx = 0
        self.gait_phase = 0.0
        self.ref_yaw = 0.0
        self.prev_action = np.zeros(37, dtype=np.float32)
        self.solve_times_ms: list[float] = []
        self.qp_fail_count = 0
        self.total_steps = 0

        self.swing_start_rel_l = np.array([0.0, 0.118, -0.743], dtype=np.float64)
        self.swing_start_rel_r = np.array([0.0, -0.118, -0.743], dtype=np.float64)
        self.prev_contact_l = True
        self.prev_contact_r = True

    def _setup_osqp_workspace(self) -> None:
        """预编译 OSQP 稀疏上三角 P 矩阵与固定线性摩擦锥约束矩阵 A_ineq。"""
        N = self.N
        rows, cols = [], []
        for j in range(self.n_vars):
            for i in range(j + 1):
                rows.append(i)
                cols.append(j)
        self.triu_rows = np.array(rows, dtype=np.int64)
        self.triu_cols = np.array(cols, dtype=np.int64)
        P_init = sparse.csc_matrix(
            (np.ones(len(self.triu_rows), dtype=np.float64), (self.triu_rows, self.triu_cols)),
            shape=(self.n_vars, self.n_vars),
        )

        mu = self.cfg.friction_mu
        foot_block = np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, -mu, 0.0, 0.0, 0.0],
                [1.0, 0.0, +mu, 0.0, 0.0, 0.0],
                [0.0, 1.0, -mu, 0.0, 0.0, 0.0],
                [0.0, 1.0, +mu, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        step_block = np.block(
            [
                [foot_block, np.zeros((8, 6), dtype=np.float64)],
                [np.zeros((8, 6), dtype=np.float64), foot_block],
            ]
        )
        A_ineq = sparse.block_diag([sparse.csc_matrix(step_block) for _ in range(N)], format="csc")
        self.n_ineq = A_ineq.shape[0]
        self._l_buf = np.zeros(self.n_ineq, dtype=np.float64)
        self._u_buf = np.zeros(self.n_ineq, dtype=np.float64)

        q_diag = np.array(
            [
                240.0, 240.0, 30.0,    # roll, pitch, yaw
                90.0, 90.0, 85.0,      # com x, y, z (注入质心相对支撑中心偏差)
                28.0, 28.0, 16.0,      # wx, wy, wz
                110.0, 110.0, 25.0,    # vx, vy, vz
            ],
            dtype=np.float64,
        )
        r_single = np.array([3.5e-3, 3.5e-3, 1.5e-3, 1.4e-2, 1.0e-2, 2.5e-2], dtype=np.float64)
        r_diag = np.concatenate([r_single, r_single])
        self.Q_blk = np.diag(np.tile(q_diag, N))
        self.R_blk = np.diag(np.tile(r_diag, N))

        self.solver = osqp.OSQP()
        self.solver.setup(
            P=P_init,
            q=np.zeros(self.n_vars, dtype=np.float64),
            A=A_ineq,
            l=self._l_buf,
            u=self._u_buf,
            verbose=False,
            warm_start=True,
            max_iter=120,
            eps_abs=2e-3,
            eps_rel=2e-3,
            polish=False,
            adaptive_rho=True,
        )

    def reset(self) -> None:
        """在每个新 Trial 开始时复位 MPC 相位、参考偏航角与平滑缓存。"""
        self.step_idx = 0
        self.gait_phase = 0.0
        _, _, yaw0 = _quat_to_euler_xyz(self.data.qpos[3:7])
        self.ref_yaw = yaw0
        self.prev_action.fill(0.0)
        self.prev_contact_l = True
        self.prev_contact_r = True
        R_z_T = _rot_z(yaw0).T
        pelvis_pos = self.data.qpos[:3].astype(np.float64)
        self.swing_start_rel_l = R_z_T @ (self.data.xpos[self.left_foot_id].astype(np.float64) - pelvis_pos)
        self.swing_start_rel_r = R_z_T @ (self.data.xpos[self.right_foot_id].astype(np.float64) - pelvis_pos)

    def _extract_state(self, obs: np.ndarray) -> Dict[str, np.ndarray | float]:
        """从 MuJoCo data 与 123 维策略观测中提取 SRBD 状态与质心/站点雅可比。"""
        quat = self.data.qpos[3:7]
        roll, pitch, yaw = _quat_to_euler_xyz(quat)

        if obs is not None and obs.shape[0] >= 9:
            proj_grav = obs[6:9].astype(np.float64)
        else:
            proj_grav = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        mujoco.mj_jacBodyCom(self.model, self.data, self._jacp_l, self._jacr_l, self.left_foot_id)
        mujoco.mj_jacBodyCom(self.model, self.data, self._jacp_r, self._jacr_r, self.right_foot_id)
        if self.imu_pelvis_site_id >= 0:
            mujoco.mj_jacSite(self.model, self.data, self._jacp_site, self._jacr_site, self.imu_pelvis_site_id)
            vel_site_world = self._jacp_site @ self.data.qvel
        else:
            vel_site_world = self.data.qvel[:3]

        pelvis_world = self.data.qpos[:3].astype(np.float64)
        com_world = self.data.subtree_com[0].astype(np.float64)
        vel_world = 0.65 * self.data.qvel[:3].astype(np.float64) + 0.35 * vel_site_world.astype(np.float64)

        R_body_to_world = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_body_to_world, quat)
        R_bw = R_body_to_world.reshape(3, 3)
        omega_world = R_bw @ self.data.qvel[3:6].astype(np.float64)

        R_z_T = _rot_z(yaw).T
        com_vel_yaw = R_z_T @ vel_world
        omega_yaw = R_z_T @ omega_world

        foot_l_world = self.data.xpos[self.left_foot_id].astype(np.float64)
        foot_r_world = self.data.xpos[self.right_foot_id].astype(np.float64)

        return {
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "proj_grav": proj_grav,
            "pelvis_world": pelvis_world,
            "com_world": com_world,
            "vel_world": vel_world,
            "com_vel_yaw": com_vel_yaw,
            "omega_yaw": omega_yaw,
            "foot_l_world": foot_l_world,
            "foot_r_world": foot_r_world,
            "foot_l_rel_yaw": R_z_T @ (foot_l_world - pelvis_world),
            "foot_r_rel_yaw": R_z_T @ (foot_r_world - pelvis_world),
        }

    def _compute_gait_schedule(self, state: Dict, cmd_vel: np.ndarray) -> Tuple[bool, bool, float, float]:
        """步态相位调度：返回 (left_contact, right_contact, left_swing_s, right_swing_s)。"""
        vx_cmd, vy_cmd, wz_cmd = float(cmd_vel[0]), float(cmd_vel[1]), float(cmd_vel[2])
        cmd_norm = np.hypot(vx_cmd, vy_cmd) + 0.4 * abs(wz_cmd)
        vel_err = np.linalg.norm(state["com_vel_yaw"][:2] - cmd_vel[:2])
        tilt_norm = np.hypot(state["roll"], state["pitch"])

        in_motion = (cmd_norm > self.cfg.stand_vel_thresh) or (vel_err > 0.14) or (tilt_norm > 0.08)
        if not in_motion:
            return True, True, 0.0, 0.0

        phi = self.gait_phase
        ds = 0.5 * self.cfg.double_support_ratio
        if phi < 0.5:
            if phi < ds or phi > (0.5 - ds):
                return True, True, 0.0, 0.0
            s_l = (phi - ds) / max(1e-4, 0.5 - 2.0 * ds)
            return False, True, float(np.clip(s_l, 0.0, 1.0)), 0.0
        else:
            phi2 = phi - 0.5
            if phi2 < ds or phi2 > (0.5 - ds):
                return True, True, 0.0, 0.0
            s_r = (phi2 - ds) / max(1e-4, 0.5 - 2.0 * ds)
            return True, False, 0.0, float(np.clip(s_r, 0.0, 1.0))

    def _plan_foothold_rel_yaw(self, side: str, state: Dict, cmd_vel: np.ndarray) -> np.ndarray:
        """在 Yaw 对齐骨盆局部水平系下规划 Raibert + Capture Point 期望落足点。"""
        com_vel_yaw = state["com_vel_yaw"]
        cmd_xy = cmd_vel[:2].astype(np.float64)

        y_nom = 0.105 if side == "left" else -0.105
        T_half = 0.5 * self.cfg.gait_period
        omega_lipm = np.sqrt(max(0.35, self.cfg.target_com_height) / self.gravity)

        p_step_rel = np.array(
            [
                self.cfg.raibert_gain * T_half * com_vel_yaw[0]
                + self.cfg.cp_gain * omega_lipm * (com_vel_yaw[0] - cmd_xy[0]),
                y_nom
                + self.cfg.raibert_gain * T_half * com_vel_yaw[1]
                + self.cfg.cp_gain * omega_lipm * (com_vel_yaw[1] - cmd_xy[1]),
                -0.743,
            ],
            dtype=np.float64,
        )
        p_step_rel[0] += -float(cmd_vel[2]) * y_nom * 0.45 * T_half
        p_step_rel[0] = float(np.clip(p_step_rel[0], -0.24, 0.26))
        if side == "left":
            p_step_rel[1] = float(np.clip(p_step_rel[1], 0.080, 0.25))
        else:
            p_step_rel[1] = float(np.clip(p_step_rel[1], -0.25, -0.080))
        return p_step_rel

    def _solve_qp_mpc(
        self,
        state: Dict,
        cmd_vel: np.ndarray,
        contact_l: bool,
        contact_r: bool,
        com_err_xy: np.ndarray,
    ) -> Tuple[np.ndarray, bool]:
        """构建紧凑 Condensed SRBD QP 并由 OSQP 实时求解最优地面反作用力/力矩 u0 (12 维)。"""
        N, nx, nu = self.N, self.nx, self.nu
        dt = self.cfg.dt_mpc
        yaw = float(state["yaw"])
        R_z_T = _rot_z(yaw).T

        yaw_err = float(np.arctan2(np.sin(yaw - self.ref_yaw), np.cos(yaw - self.ref_yaw)))
        x0 = np.array(
            [
                state["roll"],
                state["pitch"],
                yaw_err,
                float(com_err_xy[0]),
                float(com_err_xy[1]),
                float(state["com_world"][2]),
                state["omega_yaw"][0],
                state["omega_yaw"][1],
                state["omega_yaw"][2],
                state["com_vel_yaw"][0],
                state["com_vel_yaw"][1],
                state["com_vel_yaw"][2],
            ],
            dtype=np.float64,
        )

        r_l0 = R_z_T @ (state["foot_l_world"] - state["com_world"])
        r_r0 = R_z_T @ (state["foot_r_world"] - state["com_world"])

        A_d = np.eye(nx, dtype=np.float64)
        A_d[0:3, 6:9] = dt * np.eye(3, dtype=np.float64)
        A_d[3:6, 9:12] = dt * np.eye(3, dtype=np.float64)
        d_d = np.zeros(nx, dtype=np.float64)
        d_d[5] = -0.5 * self.gravity * dt * dt
        d_d[11] = -self.gravity * dt

        S_x = np.zeros((nx * N, nx), dtype=np.float64)
        S_u = np.zeros((nx * N, nu * N), dtype=np.float64)
        S_d = np.zeros(nx * N, dtype=np.float64)
        X_ref = np.zeros(nx * N, dtype=np.float64)
        U_ref = np.zeros(nu * N, dtype=np.float64)

        vx_cmd, vy_cmd, wz_cmd = float(cmd_vel[0]), float(cmd_vel[1]), float(cmd_vel[2])
        A_pow = np.eye(nx, dtype=np.float64)
        d_acc = np.zeros(nx, dtype=np.float64)
        B_list = []

        for k in range(N):
            phi_k = (self.gait_phase + (k * dt) / self.cfg.gait_period) % 1.0
            ds = 0.5 * self.cfg.double_support_ratio
            if k == 0:
                c_l_k, c_r_k = contact_l, contact_r
            else:
                if phi_k < 0.5:
                    c_l_k = (phi_k < ds) or (phi_k > 0.5 - ds)
                    c_r_k = True
                else:
                    phi2 = phi_k - 0.5
                    c_l_k = True
                    c_r_k = (phi2 < ds) or (phi2 > 0.5 - ds)

            shift = np.array([vx_cmd * k * dt, vy_cmd * k * dt, 0.0], dtype=np.float64)
            r_l_k = r_l0 - shift
            r_r_k = r_r0 - shift

            B_k = np.zeros((nx, nu), dtype=np.float64)
            if c_l_k:
                B_k[6:9, 0:3] = dt * (self.inertia_inv @ _skew(r_l_k))
                B_k[6:9, 3:6] = dt * self.inertia_inv
                B_k[9:12, 0:3] = (dt / self.mass) * np.eye(3, dtype=np.float64)
            if c_r_k:
                B_k[6:9, 6:9] = dt * (self.inertia_inv @ _skew(r_r_k))
                B_k[6:9, 9:12] = dt * self.inertia_inv
                B_k[9:12, 6:9] = (dt / self.mass) * np.eye(3, dtype=np.float64)
            B_list.append(B_k)

            self._fill_step_bounds(k, c_l_k, c_r_k)

            n_sup = int(c_l_k) + int(c_r_k)
            fz_ref = (self.mass * self.gravity / n_sup) if n_sup > 0 else 0.0
            if c_l_k:
                U_ref[k * nu + 2] = fz_ref
            if c_r_k:
                U_ref[k * nu + 8] = fz_ref

            t_k = (k + 1) * dt
            X_ref[k * nx : (k + 1) * nx] = np.array(
                [
                    0.0, 0.0, wz_cmd * t_k,
                    vx_cmd * t_k, vy_cmd * t_k, self.cfg.target_com_height,
                    0.0, 0.0, wz_cmd,
                    vx_cmd, vy_cmd, 0.0,
                ],
                dtype=np.float64,
            )

            A_pow = A_d @ A_pow
            d_acc = A_d @ d_acc + d_d
            S_x[k * nx : (k + 1) * nx, :] = A_pow
            S_d[k * nx : (k + 1) * nx] = d_acc

            A_j = np.eye(nx, dtype=np.float64)
            for j in range(k, -1, -1):
                S_u[k * nx : (k + 1) * nx, j * nu : (j + 1) * nu] = A_j @ B_list[j]
                if j > 0:
                    A_j = A_j @ A_d

        H = S_u.T @ self.Q_blk @ S_u + self.R_blk
        H = 0.5 * (H + H.T) + 1e-6 * np.eye(self.n_vars, dtype=np.float64)
        e_x = S_x @ x0 + S_d - X_ref
        g_vec = S_u.T @ (self.Q_blk @ e_x) - self.R_blk @ U_ref

        Px = H[self.triu_rows, self.triu_cols]
        try:
            if np.any(self._l_buf > self._u_buf) or not np.all(np.isfinite(Px)) or not np.all(np.isfinite(g_vec)):
                return self._fallback_wrench(state, cmd_vel, contact_l, contact_r), False
            self.solver.update(Px=Px, q=g_vec, l=self._l_buf, u=self._u_buf)
            res = self.solver.solve()
            ok = (
                res.info.status_val in (1, 2)
                and res.x is not None
                and np.all(np.isfinite(res.x[:nu]))
            )
            if not ok:
                return self._fallback_wrench(state, cmd_vel, contact_l, contact_r), False
            return res.x[:nu].astype(np.float64), True
        except Exception:
            return self._fallback_wrench(state, cmd_vel, contact_l, contact_r), False

    def _fill_step_bounds(self, k: int, c_l: bool, c_r: bool) -> None:
        """填充第 k 个预测步的支撑足摩擦锥约束与摆动足零力约束。"""
        base = k * 16
        inf = 1e6
        for foot_idx, active in enumerate((c_l, c_r)):
            off = base + foot_idx * 8
            if active:
                self._l_buf[off : off + 8] = np.array(
                    [
                        self.cfg.fz_min,
                        -inf,
                        0.0,
                        -inf,
                        0.0,
                        -self.cfg.tau_ankle_roll_max,
                        -self.cfg.tau_ankle_pitch_max,
                        -self.cfg.tau_yaw_max,
                    ],
                    dtype=np.float64,
                )
                self._u_buf[off : off + 8] = np.array(
                    [
                        self.cfg.fz_max,
                        0.0,
                        inf,
                        0.0,
                        inf,
                        self.cfg.tau_ankle_roll_max,
                        self.cfg.tau_ankle_pitch_max,
                        self.cfg.tau_yaw_max,
                    ],
                    dtype=np.float64,
                )
            else:
                self._l_buf[off : off + 8] = 0.0
                self._u_buf[off : off + 8] = 0.0

    def _fallback_wrench(
        self,
        state: Dict,
        cmd_vel: np.ndarray,
        contact_l: bool,
        contact_r: bool,
    ) -> np.ndarray:
        """当 OSQP 遇到不可解边界时执行的直觉 PD 平衡力分配兜底策略。"""
        w = np.zeros(12, dtype=np.float64)
        n_sup = max(1, int(contact_l) + int(contact_r))
        fz = (
            self.mass * self.gravity
            + 300.0 * (self.cfg.target_com_height - float(state["com_world"][2]))
            - 50.0 * float(state["com_vel_yaw"][2])
        ) / n_sup
        fz = float(np.clip(fz, self.cfg.fz_min, self.cfg.fz_max))

        fx = float(np.clip(100.0 * (cmd_vel[0] - state["com_vel_yaw"][0]), -0.4 * fz, 0.4 * fz))
        fy = float(np.clip(100.0 * (cmd_vel[1] - state["com_vel_yaw"][1]), -0.4 * fz, 0.4 * fz))
        tx = float(np.clip(-40.0 * state["roll"] - 6.0 * state["omega_yaw"][0], -5.0, 5.0))
        ty = float(np.clip(-60.0 * state["pitch"] - 8.0 * state["omega_yaw"][1], -12.0, 12.0))
        tz = float(np.clip(35.0 * (cmd_vel[2] - state["omega_yaw"][2]), -3.0, 3.0))

        if contact_l:
            w[0:6] = [fx / n_sup, fy / n_sup, fz, tx / n_sup, ty / n_sup, tz / n_sup]
        if contact_r:
            w[6:12] = [fx / n_sup, fy / n_sup, fz, tx / n_sup, ty / n_sup, tz / n_sup]
        return w

    def _compute_swing_ik(
        self,
        side: str,
        s: float,
        goal_rel_yaw: np.ndarray,
        state: Dict,
        cmd_vel: np.ndarray,
    ) -> np.ndarray:
        """
        解耦式摆动腿控制（消除重复抬脚导致的滞空冲突）：
        - 水平落足点 [dx, dy, 0] 由 MuJoCo 雅可比 DLS 逆解映射；
        - 垂直抬脚采用简洁平滑半正弦 (s>=0.82 提前落回准备着地)。
        """
        if side == "left":
            jacp = self._jacp_l[:, self.left_leg_dof_idx]
            def_leg = ISAAC_G1_37_DEFAULT_POS[self.left_leg_isaac_idx].astype(np.float64)
            start_rel = self.swing_start_rel_l
            cur_rel = state["foot_l_rel_yaw"]
        else:
            jacp = self._jacp_r[:, self.right_leg_dof_idx]
            def_leg = ISAAC_G1_37_DEFAULT_POS[self.right_leg_isaac_idx].astype(np.float64)
            start_rel = self.swing_start_rel_r
            cur_rel = state["foot_r_rel_yaw"]

        s_clip = float(np.clip(s, 0.0, 1.0))
        # 在摆动末段 s > 0.78 加速收脚，确保双足切换前足底稳稳接触地面
        s_lift = min(1.0, s_clip / 0.78)
        lift = float(np.sin(np.pi * s_lift))
        xy_prog = 0.5 * (1.0 - float(np.cos(np.pi * min(1.0, s_clip / 0.75))))

        # 基于实际足端位置的闭环水平插值误差 [dx_err, dy_err, 0] 送入雅可比逆解
        desired_xy_yaw = start_rel[:2] + (goal_rel_yaw[:2] - start_rel[:2]) * xy_prog
        err_xy_yaw = np.array(
            [
                float(np.clip(desired_xy_yaw[0] - cur_rel[0], -0.18, 0.18)),
                float(np.clip(desired_xy_yaw[1] - cur_rel[1], -0.15, 0.15)),
                0.0,
            ],
            dtype=np.float64,
        )
        R_z = _rot_z(float(state["yaw"]))
        delta_world = R_z @ err_xy_yaw

        JJT = jacp @ jacp.T + (self.cfg.ik_damping ** 2) * np.eye(3, dtype=np.float64)
        dq_ik = jacp.T @ np.linalg.solve(JJT, self.cfg.ik_gain * delta_world)

        q_target = def_leg.copy()
        q_target[0] += -0.26 * lift + dq_ik[0]
        q_target[1] += dq_ik[1]
        q_target[2] += 0.25 * float(cmd_vel[2]) * float(np.sin(0.5 * np.pi * s_clip))
        q_target[3] += 0.52 * lift + dq_ik[3]
        q_target[4] = -(q_target[0] + q_target[3]) - 0.85 * state["pitch"]
        q_target[5] = -q_target[1] - 0.85 * state["roll"]
        return np.clip(q_target, def_leg - 0.55, def_leg + 0.55)

    def compute_action(self, obs: np.ndarray) -> np.ndarray:
        """执行一次完整的 50Hz QP-MPC 状态估计、优化求解与 37 维动作映射。"""
        t0 = time.perf_counter()
        self.total_steps += 1
        # 动态同步当前总质量（兼容随机负载 payload_mass_kg 漂移）
        self.mass = float(mujoco.mj_getTotalmass(self.model))
        cmd_vel = self.arena.cmd_vel.astype(np.float64)
        state = self._extract_state(obs)

        yaw_cur = float(state["yaw"])
        yaw_diff = float(np.arctan2(np.sin(self.ref_yaw - yaw_cur), np.cos(self.ref_yaw - yaw_cur)))
        yaw_diff = float(np.clip(yaw_diff, -0.25, 0.25))
        self.ref_yaw = yaw_cur + yaw_diff

        contact_l, contact_r, s_l, s_r = self._compute_gait_schedule(state, cmd_vel)

        if self.prev_contact_l and not contact_l:
            self.swing_start_rel_l = state["foot_l_rel_yaw"].copy()
        if self.prev_contact_r and not contact_r:
            self.swing_start_rel_r = state["foot_r_rel_yaw"].copy()
        self.prev_contact_l = contact_l
        self.prev_contact_r = contact_r

        R_z = _rot_z(yaw_cur)
        R_z_T = R_z.T
        if contact_l and contact_r:
            sup_center_w = 0.5 * (state["foot_l_world"] + state["foot_r_world"])
        elif contact_l:
            sup_center_w = state["foot_l_world"]
        else:
            sup_center_w = state["foot_r_world"]
        com_rel_sup = R_z_T @ (state["com_world"] - sup_center_w)
        com_err_xy = np.array(
            [
                float(np.clip(com_rel_sup[0] - 0.015, -0.15, 0.15)),
                float(np.clip(com_rel_sup[1], -0.15, 0.15)),
            ],
            dtype=np.float64,
        )

        # 行走指令明显时让 x0[3:5] 归零追踪速度，站立/减速时引入相对支撑误差稳住重心
        cmd_norm = float(np.hypot(cmd_vel[0], cmd_vel[1]))
        qp_pos_err = com_err_xy if cmd_norm < 0.08 else 0.25 * com_err_xy

        wrench_yaw, qp_ok = self._solve_qp_mpc(state, cmd_vel, contact_l, contact_r, qp_pos_err)
        self.ref_yaw += float(cmd_vel[2]) * self.cfg.control_dt
        if not qp_ok:
            self.qp_fail_count += 1

        n_sup = max(1, int(contact_l) + int(contact_r))
        fz_nom = (self.mass * self.gravity) / n_sup
        delta_w_l_yaw = wrench_yaw[0:6].copy()
        delta_w_r_yaw = wrench_yaw[6:12].copy()
        if contact_l:
            delta_w_l_yaw[2] -= fz_nom
        if contact_r:
            delta_w_r_yaw[2] -= fz_nom

        df_l_w = R_z @ delta_w_l_yaw[0:3]
        dt_l_w = R_z @ delta_w_l_yaw[3:6]
        df_r_w = R_z @ delta_w_r_yaw[0:3]
        dt_r_w = R_z @ delta_w_r_yaw[3:6]

        q_target_37 = ISAAC_G1_37_DEFAULT_POS.astype(np.float64).copy()

        roll_sway = 0.0
        if contact_l and not contact_r:
            roll_sway = 0.020
        elif contact_r and not contact_l:
            roll_sway = -0.020
        roll_err = float(state["roll"] - roll_sway)
        pitch_err = float(state["pitch"])
        single_leg_boost = 0.025 if (contact_l != contact_r) else 0.0

        if contact_l:
            J_l = np.vstack([self._jacp_l[:, self.left_leg_dof_idx], self._jacr_l[:, self.left_leg_dof_idx]])
            tau_l = -J_l.T @ np.concatenate([df_l_w, dt_l_w])
            kp_l = ISAAC_G1_37_KP[self.left_leg_isaac_idx].astype(np.float64)
            dq_ff_l = np.clip(self.cfg.torque_scale * (tau_l / kp_l), -0.22, 0.22)
            dq_ff_l[2] *= 0.2
            q_l = ISAAC_G1_37_DEFAULT_POS[self.left_leg_isaac_idx].astype(np.float64) + dq_ff_l
            q_l[0] += 0.75 * pitch_err + 0.09 * state["omega_yaw"][1] + 0.5 * single_leg_boost
            q_l[1] += 0.45 * roll_err + 0.06 * state["omega_yaw"][0]
            q_l[2] += -0.05 * yaw_diff + 0.015 * state["omega_yaw"][2]
            q_l[3] += -single_leg_boost
            q_l[4] += 1.25 * pitch_err + 0.15 * state["omega_yaw"][1]
            q_l[5] += 0.65 * roll_err + 0.09 * state["omega_yaw"][0]
            q_target_37[self.left_leg_isaac_idx] = q_l
        else:
            goal_rel_l = self._plan_foothold_rel_yaw("left", state, cmd_vel)
            q_target_37[self.left_leg_isaac_idx] = self._compute_swing_ik("left", s_l, goal_rel_l, state, cmd_vel)

        if contact_r:
            J_r = np.vstack([self._jacp_r[:, self.right_leg_dof_idx], self._jacr_r[:, self.right_leg_dof_idx]])
            tau_r = -J_r.T @ np.concatenate([df_r_w, dt_r_w])
            kp_r = ISAAC_G1_37_KP[self.right_leg_isaac_idx].astype(np.float64)
            dq_ff_r = np.clip(self.cfg.torque_scale * (tau_r / kp_r), -0.22, 0.22)
            dq_ff_r[2] *= 0.2
            q_r = ISAAC_G1_37_DEFAULT_POS[self.right_leg_isaac_idx].astype(np.float64) + dq_ff_r
            q_r[0] += 0.75 * pitch_err + 0.09 * state["omega_yaw"][1] + 0.5 * single_leg_boost
            q_r[1] += 0.45 * roll_err + 0.06 * state["omega_yaw"][0]
            q_r[2] += -0.05 * yaw_diff + 0.015 * state["omega_yaw"][2]
            q_r[3] += -single_leg_boost
            q_r[4] += 1.25 * pitch_err + 0.15 * state["omega_yaw"][1]
            q_r[5] += 0.65 * roll_err + 0.09 * state["omega_yaw"][0]
            q_target_37[self.right_leg_isaac_idx] = q_r
        else:
            goal_rel_r = self._plan_foothold_rel_yaw("right", state, cmd_vel)
            q_target_37[self.right_leg_isaac_idx] = self._compute_swing_ik("right", s_r, goal_rel_r, state, cmd_vel)

        torso_idx = self.name_to_isaac_idx["torso_joint"]
        q_target_37[torso_idx] = 0.0

        raw_action = (q_target_37 - ISAAC_G1_37_DEFAULT_POS.astype(np.float64)) / float(self.arena.action_scale)
        smoothed_action = 0.80 * raw_action + 0.20 * self.prev_action.astype(np.float64)
        action = np.clip(smoothed_action, -10.0, 10.0).astype(np.float32)

        if not np.all(np.isfinite(action)):
            action = np.zeros(37, dtype=np.float32)
            self.qp_fail_count += 1

        self.prev_action = action.copy()
        self.step_idx += 1
        self.gait_phase = (self.gait_phase + self.cfg.control_dt / self.cfg.gait_period) % 1.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.solve_times_ms.append(elapsed_ms)
        return action

    def get_solver_stats(self) -> Dict[str, float | int]:
        """汇总 QP-MPC 控制器的计算延迟与回退统计指标。"""
        if not self.solve_times_ms:
            return {"mean_solve_ms": 0.0, "p95_solve_ms": 0.0, "max_solve_ms": 0.0, "qp_fail_count": 0, "total_steps": 0}
        arr = np.asarray(self.solve_times_ms, dtype=np.float64)
        return {
            "mean_solve_ms": round(float(np.mean(arr)), 4),
            "p95_solve_ms": round(float(np.percentile(arr, 95)), 4),
            "max_solve_ms": round(float(np.max(arr)), 4),
            "qp_fail_count": int(self.qp_fail_count),
            "total_steps": int(self.total_steps),
        }