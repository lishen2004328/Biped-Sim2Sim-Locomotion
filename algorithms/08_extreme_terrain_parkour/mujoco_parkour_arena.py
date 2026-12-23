"""
Unitree G1 12-DoF MuJoCo 极限地形 Sim-to-Sim 物理考场（爬高楼梯 + 深坑梅花桩）
严格基于只读官方 g1_12dof.xml 在内存中注入 3D 物理赛道（绝不修改 src/envs/）：
  1. track="stairs"：平地起步 -> 6 级上行楼梯(每级 10~14cm 高、32cm 宽) -> 平台 -> 下行楼梯
  2. track="stepping_stones"：平地起步 -> 交错悬空梅花桩(桩宽 36~46cm、缝隙 10~18cm、落差 ±4cm、深坑 -0.35m)
  3. 实时调用 mujoco.mj_ray 对齐 IsaacLab D435iLocalScanCfg (24 维前向带噪高程栅格)，
     与 188D 本体 4 帧历史拼接成 212D 零特权部署观测。
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Optional

import mujoco
import numpy as np

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
ALGO06_GUARD_DIR = os.path.join(ROOT_DIR, "algorithms", "06_sim2real_hardened", "cpp_safety_guard")
for p in (ROOT_DIR, ALGO06_GUARD_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from safety_guard_py import CppSafetyGuard  # noqa: E402
from src.envs.g1_12dof_mujoco_arena import (  # noqa: E402
    ASSETS_DIR,
    G1_12_DEFAULT_POS,
    G1_12_JOINTS,
    G1_12_KD,
    G1_12_KP,
    UnitreeG112DoFMuJoCoArena,
    _quat_rotate_inverse,
)


def _compute_d435i_ray_offsets(offset_x: float = 0.55) -> np.ndarray:
    """严格对齐 IsaacLab GridPatternCfg(resolution=0.15, size=[0.75, 0.45], ordering='xy') + offset=(offset_x, 0.0)。"""
    x = np.arange(-0.375, 0.375 + 1e-9, 0.15) + float(offset_x)
    y = np.arange(-0.225, 0.225 + 1e-9, 0.15)
    gx, gy = np.meshgrid(x, y, indexing="xy")
    return np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float64)  # (24, 2)


def build_parkour_scene_xml(
    track: str = "stairs",
    step_height: float = 0.12,
    stone_width: float = 0.42,
    stone_gap: float = 0.14,
    rng: Optional[np.random.Generator] = None,
) -> str:
    """在官方 g1_12dof.xml 基础上构建楼梯或梅花桩 3D 物理赛道 XML（terrain geom 全部位于 group=4）。"""
    if rng is None:
        rng = np.random.default_rng(42)

    g1_xml_path = os.path.join(ASSETS_DIR, "g1_12dof.xml").replace("\\", "/")
    with open(g1_xml_path, "r", encoding="utf-8") as f:
        xml_text = f.read()

    mesh_dir = os.path.join(ASSETS_DIR, "meshes").replace("\\", "/")
    xml_text = xml_text.replace('meshdir="meshes/"', f'meshdir="{mesh_dir}/"')
    xml_text = xml_text.replace('meshdir="meshes"', f'meshdir="{mesh_dir}/"')

    vis_block = (
        '  <visual>\n'
        '    <headlight diffuse="0.62 0.62 0.62" ambient="0.20 0.20 0.20" specular="0.75 0.75 0.75"/>\n'
        '    <global azimuth="-135" elevation="-16" offwidth="1280" offheight="960"/>\n'
        '  </visual>\n'
    )
    tex_block = (
        '  <texture type="skybox" builtin="gradient" rgb1="0.09 0.13 0.21" rgb2="0.02 0.03 0.06" width="256" height="256"/>\n'
        '  <texture type="2d" name="base_grid" builtin="checker" mark="edge" rgb1="0.22 0.26 0.34" rgb2="0.16 0.19 0.26" markrgb="0.45 0.56 0.70" width="300" height="300"/>\n'
        '  <material name="base_mat" texture="base_grid" texuniform="true" texrepeat="6 6" reflectance="0.1"/>\n'
    )
    xml_text = xml_text.replace("<asset>", vis_block + "<asset>\n" + tex_block, 1)

    geoms: List[str] = [
        '    <light pos="3.0 -2.0 5.0" dir="-0.4 0.3 -1.0" directional="true" castshadow="true"/>',
    ]

    if track == "stairs":
        # 底层大安全底板
        geoms.append(
            '    <geom name="terrain_floor" group="4" type="plane" pos="0 0 -0.35" size="20 20 0.1" '
            'condim="3" friction="1.0 0.005 0.0001" material="base_mat"/>'
        )
        # 1.8m 起步平台（顶面 z = 0.0，半宽 2.5m 防止轻微偏航侧坠）
        geoms.append(
            '    <geom name="start_plat" group="4" type="box" pos="0.0 0 -0.175" size="0.90 2.5 0.175" '
            'condim="3" friction="1.0 0.005 0.0001" rgba="0.30 0.36 0.45 1"/>'
        )
        # 6 级上行楼梯 (x 从 0.90 到 2.82, 每级宽 0.32m, 高 step_height)
        cur_x = 0.90
        step_w = 0.32
        num_up = 6
        for i in range(1, num_up + 1):
            top_z = i * step_height
            half_h = (top_z + 0.35) / 2.0
            center_z = top_z - half_h
            cx = cur_x + step_w * (i - 0.5)
            tint = 0.34 + 0.06 * i
            geoms.append(
                f'    <geom name="stair_up_{i}" group="4" type="box" pos="{cx:.4f} 0 {center_z:.4f}" '
                f'size="{step_w/2:.4f} 2.5 {half_h:.4f}" condim="3" friction="1.0 0.005 0.0001" '
                f'rgba="{tint:.2f} {0.42+0.03*i:.2f} {0.58-0.02*i:.2f} 1"/>'
            )
        # 顶部平台 (1.2m 长)
        plat_x = cur_x + num_up * step_w + 0.60
        top_z = num_up * step_height
        half_h = (top_z + 0.35) / 2.0
        geoms.append(
            f'    <geom name="stair_top" group="4" type="box" pos="{plat_x:.4f} 0 {top_z - half_h:.4f}" '
            f'size="0.60 2.5 {half_h:.4f}" condim="3" friction="1.0 0.005 0.0001" rgba="0.72 0.62 0.36 1"/>'
        )
        # 6 级下行楼梯
        down_start = cur_x + num_up * step_w + 1.20
        for i in range(1, num_up + 1):
            d_top = (num_up - i) * step_height
            d_half = (d_top + 0.35) / 2.0
            cx = down_start + step_w * (i - 0.5)
            geoms.append(
                f'    <geom name="stair_dn_{i}" group="4" type="box" pos="{cx:.4f} 0 {d_top - d_half:.4f}" '
                f'size="{step_w/2:.4f} 2.5 {d_half:.4f}" condim="3" friction="1.0 0.005 0.0001" rgba="0.40 0.52 0.65 1"/>'
            )
        # 终点平台
        end_x = down_start + num_up * step_w + 1.5
        geoms.append(
            f'    <geom name="stair_end" group="4" type="box" pos="{end_x:.4f} 0 -0.175" '
            'size="1.5 2.5 0.175" condim="3" friction="1.0 0.005 0.0001" rgba="0.28 0.34 0.42 1"/>'
        )

    elif track == "stepping_stones":
        # 深坑底板 z = -0.35 m (掉下即踩坑终止)
        geoms.append(
            '    <geom name="pit_floor" group="4" type="plane" pos="0 0 -0.35" size="20 20 0.1" '
            'condim="3" friction="1.0 0.005 0.0001" rgba="0.12 0.14 0.20 1"/>'
        )
        # 起步安全台 (1.5m 长, 顶面 z = 0.0)
        geoms.append(
            '    <geom name="stone_start" group="4" type="box" pos="0.0 0 -0.175" size="0.75 1.4 0.175" '
            'condim="3" friction="1.0 0.005 0.0001" rgba="0.32 0.38 0.48 1"/>'
        )
        # 10 排交错悬空梅花桩（左右两列 + 中间交错，宽度 stone_width，缝隙 stone_gap，高低差 ±3.5cm）
        cur_x = 0.75 + stone_gap
        for row in range(10):
            cx = cur_x + stone_width * 0.5
            # 在 y 方向铺设 3 块有横向小间隙的桩，允许跨步纠偏
            y_centers = [-0.62, 0.0, 0.62] if row % 2 == 0 else [-0.42, 0.12, 0.66]
            for col_idx, cy in enumerate(y_centers):
                dz = float(rng.uniform(-0.035, 0.035))
                top_z = dz
                half_h = (top_z + 0.35) / 2.0
                cz = top_z - half_h
                w_x = stone_width * float(rng.uniform(0.92, 1.08))
                w_y = stone_width * float(rng.uniform(0.95, 1.15))
                col_rgb = "0.78 0.64 0.34 1" if (row + col_idx) % 2 == 0 else "0.52 0.62 0.72 1"
                geoms.append(
                    f'    <geom name="stone_{row}_{col_idx}" group="4" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
                    f'size="{w_x/2:.4f} {w_y/2:.4f} {half_h:.4f}" condim="3" friction="1.0 0.005 0.0001" rgba="{col_rgb}"/>'
                )
            cur_x += stone_width + stone_gap
        # 终点稳态平台
        geoms.append(
            f'    <geom name="stone_end" group="4" type="box" pos="{cur_x + 1.2:.4f} 0 -0.175" '
            'size="1.2 1.4 0.175" condim="3" friction="1.0 0.005 0.0001" rgba="0.28 0.48 0.42 1"/>'
        )
    else:
        raise ValueError(f"不支持的赛道类型: {track}")

    xml_text = xml_text.replace("<worldbody>", "<worldbody>\n" + "\n".join(geoms) + "\n", 1)
    return xml_text


class MuJoCoParkourArena(UnitreeG112DoFMuJoCoArena):
    """高楼梯 / 梅花桩 MuJoCo Sim-to-Sim 物理考场（212D = 188D 本体历史 + 24D D435i 前向带噪深度栅格）。"""

    def __init__(
        self,
        track: str = "stairs",
        gait_period: float = 0.6,
        action_scale: float = 0.25,
        use_cpp_guard: bool = True,
        d435i_offset_x: float = 0.55,
        min_rel_height: float = 0.34,
    ):
        super().__init__(obs_mode="student_47_hist4", gait_period=gait_period, action_scale=action_scale)
        self.track = track
        self.use_cpp_guard = bool(use_cpp_guard)
        self.d435i_offset_x = float(d435i_offset_x)
        self.min_rel_height = float(min_rel_height)
        self.ray_offsets = _compute_d435i_ray_offsets(offset_x=self.d435i_offset_x)  # (24, 2)
        self._ray_geomgroup = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)
        self._ray_geomid = np.zeros(1, dtype=np.int32)
        self._ray_rng = np.random.default_rng(42)

        self.guard: Optional[CppSafetyGuard] = (
            CppSafetyGuard(
                action_scale=action_scale,
                max_delta_q_per_step=0.90,
                tilt_estop_deg=58.0,
                torque_safety_ratio=0.96,
                latch_estop=True,
            )
            if self.use_cpp_guard
            else None
        )
        self.delay_substeps = 5  # 默认 12.5ms (5 * 2.5ms)
        self._target_q_hist = np.tile(G1_12_DEFAULT_POS.astype(np.float64), (3, 1))
        self.last_d435i_scan = np.zeros(24, dtype=np.float32)

    def rebuild_track(
        self,
        rng: np.random.Generator,
        step_height: float = 0.12,
        stone_width: float = 0.42,
        stone_gap: float = 0.14,
        friction: float = 0.90,
        payload_mass_kg: float = 0.0,
        cmd_vel: Optional[np.ndarray] = None,
        delay_substeps: int = 5,
    ) -> np.ndarray:
        self._ray_rng = rng
        xml_str = build_parkour_scene_xml(
            track=self.track,
            step_height=step_height,
            stone_width=stone_width,
            stone_gap=stone_gap,
            rng=rng,
        )
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.model.opt.timestep = float(self.sim_dt)
        self.data = mujoco.MjData(self.model)

        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.base_pelvis_mass = float(self.model.body_mass[self.pelvis_body_id])
        self.floor_geom_id = -1

        self.mj_qpos_adr, self.mj_dof_adr, self.isaac_act_ids = [], [], []
        self.act_torque_low = np.full(self.model.nu, -139.0, dtype=np.float64)
        self.act_torque_high = np.full(self.model.nu, 139.0, dtype=np.float64)
        jnt_to_act = {}
        for act_id in range(self.model.nu):
            jnt_id = int(self.model.actuator_trnid[act_id, 0])
            jnt_to_act[jnt_id] = act_id
            if self.model.jnt_actfrclimited[jnt_id]:
                self.act_torque_low[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 0])
                self.act_torque_high[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 1])
        for name in G1_12_JOINTS:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.isaac_act_ids.append(jnt_to_act[jnt_id])
            self.mj_qpos_adr.append(int(self.model.jnt_qposadr[jnt_id]))
            self.mj_dof_adr.append(int(self.model.jnt_dofadr[jnt_id]))

        # 将环境 group=4 的所有地形 geom 摩擦统一设为试验随机摩擦
        for gid in range(self.model.ngeom):
            if self.model.geom_group[gid] == 4:
                self.model.geom_friction[gid, 0] = float(friction)
                self.model.geom_priority[gid] = 1

        self.model.body_mass[self.pelvis_body_id] = max(2.0, self.base_pelvis_mass + float(payload_mass_kg))
        self.delay_substeps = int(delay_substeps)
        self._target_q_hist = np.tile(G1_12_DEFAULT_POS.astype(np.float64), (3, 1))

        self.data.qpos[2] = 0.79
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for i, adr in enumerate(self.mj_qpos_adr):
            self.data.qpos[adr] = float(G1_12_DEFAULT_POS[i])
        mujoco.mj_forward(self.model, self.data)

        self.last_action.fill(0.0)
        self.last_torques.fill(0.0)
        self.step_count = 0
        self.cmd_vel = np.asarray(cmd_vel if cmd_vel is not None else [0.65, 0.0, 0.0], dtype=np.float32)

        terms = self._compute_student_terms_47()
        for buf, term in zip(self._hist_buffers, terms):
            buf.clear()
            for _ in range(self.history_length):
                buf.append(term.copy())
        if self.guard is not None:
            self.guard.reset()
        return self.get_parkour_obs()

    def _raycast_ground_z(self, wx: float, wy: float, z_start: float) -> float:
        pnt = np.array([wx, wy, z_start], dtype=np.float64)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        dist = mujoco.mj_ray(self.model, self.data, pnt, vec, self._ray_geomgroup, 1, -1, self._ray_geomid)
        if dist < 0.0:
            return -0.35
        return float(z_start - dist)

    def _compute_d435i_scan(self) -> np.ndarray:
        """计算 24 维前向局部带噪深度栅格，严格等价于 IsaacLab D435iLocalScanCfg。"""
        px, py, pz = float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2])
        w, x, y, z = [float(v) for v in self.data.qpos[3:7]]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        cy, sy = math.cos(yaw), math.sin(yaw)

        z_start = pz + 5.0
        scan = np.zeros(24, dtype=np.float32)
        for i, (lx, ly) in enumerate(self.ray_offsets):
            wx = px + cy * lx - sy * ly
            wy = py + sy * lx + cy * ly
            hit_z = self._raycast_ground_z(wx, wy, z_start)
            noise = float(self._ray_rng.uniform(-0.025, 0.025))
            scan[i] = np.clip((pz - hit_z - 0.5) + noise, -1.0, 1.0)
        self.last_d435i_scan = scan
        return scan

    def get_parkour_obs(self) -> np.ndarray:
        obs_188 = self.get_student_obs_47_hist4()
        obs_24 = self._compute_d435i_scan()
        return np.concatenate([obs_188, obs_24]).astype(np.float32)

    def step(self, action_12: np.ndarray) -> Dict[str, object]:
        raw_act = np.clip(np.asarray(action_12, dtype=np.float64), -10.0, 10.0)
        q_now = np.array([self.data.qpos[adr] for adr in self.mj_qpos_adr], dtype=np.float64)
        dq_now = np.array([self.data.qvel[adr] for adr in self.mj_dof_adr], dtype=np.float64)
        quat_now = self.data.qpos[3:7]
        proj_grav_now = _quat_rotate_inverse(quat_now, np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float64)

        estop_active = False
        if self.guard is not None:
            _, safe_q_des, _, _, estop_active = self.guard.filter_control_step(raw_act, q_now, dq_now, proj_grav_now)
            target_q_cmd = safe_q_des
        else:
            target_q_cmd = G1_12_DEFAULT_POS.astype(np.float64) + self.action_scale * raw_act

        self._target_q_hist[0] = self._target_q_hist[1]
        self._target_q_hist[1] = self._target_q_hist[2]
        self._target_q_hist[2] = target_q_cmd

        for sub_idx in range(self.decimation):
            frames_ago = max(0, min(2, (self.delay_substeps - sub_idx + 7) // 8))
            delayed_q_des = self._target_q_hist[2 - frames_ago]
            q_sub = np.array([self.data.qpos[adr] for adr in self.mj_qpos_adr], dtype=np.float64)
            dq_sub = np.array([self.data.qvel[adr] for adr in self.mj_dof_adr], dtype=np.float64)

            if self.guard is not None:
                tau_12, _ = self.guard.filter_substep_torques(delayed_q_des, q_sub, dq_sub, estop_active)
            else:
                tau_12 = G1_12_KP.astype(np.float64) * (delayed_q_des - q_sub) - G1_12_KD.astype(np.float64) * dq_sub

            ctrl = np.zeros(self.model.nu, dtype=np.float64)
            for i, act_id in enumerate(self.isaac_act_ids):
                ctrl[act_id] = tau_12[i]
            ctrl = np.clip(ctrl, self.act_torque_low, self.act_torque_high)
            self.data.ctrl[:] = ctrl
            mujoco.mj_step(self.model, self.data)

        cur_torques = self.data.ctrl.astype(np.float32).copy()
        torque_diff = float(np.linalg.norm(cur_torques - self.last_torques))
        self.last_torques = cur_torques
        self.last_action = raw_act.astype(np.float32).copy()
        self.step_count += 1

        terms = self._compute_student_terms_47()
        for buf, term in zip(self._hist_buffers, terms):
            buf.append(term.copy())

        quat = self.data.qpos[3:7]
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        px, py, pz = float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2])
        ground_z = self._raycast_ground_z(px, py, pz + 0.5)
        rel_h = pz - ground_z
        # 梅花桩跨缝时质心正下方可能是缝隙，不可用单点 ground_z 误判，直接以实测骨盆高度 pz < 0.45 判真掉坑/跌倒
        if self.track == "stepping_stones":
            fallen = bool(pz < 0.45 or proj_grav[2] > -0.50)
        else:
            fallen = bool(rel_h < self.min_rel_height or proj_grav[2] > -0.50)

        lin_vel_body = _quat_rotate_inverse(quat, self.data.qvel[:3])
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)

        return {
            "obs": self.get_parkour_obs(),
            "pelvis_height": pz,
            "rel_height": rel_h,
            "ground_z": ground_z,
            "x_pos": px,
            "fallen": fallen,
            "lin_vel": lin_vel_body,
            "ang_vel": ang_vel_body,
            "torque_diff": torque_diff,
        }
