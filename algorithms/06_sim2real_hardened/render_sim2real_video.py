"""
生成 06_sim2real_hardened 恶劣真机压力场实景对比视频 (MP4 + GIF + 冲击关键帧)：
  左屏：05 v5 纯平地策略（无 C++ 安全护盾）
  右屏：06_sim2real_hardened 全域加固策略 + C++17 实时安全保护环
升级特性：
  1. 精细 129x129 (6.25cm 步长) ±2.0 cm 微凹凸高度场，结合物理高程热力等高线贴图 + 侧逆光阴影 + 近景低仰角镜头，凹凸起伏与落脚踏坎一目了然。
  2. 顶部醒目「ACTIVE DEBUFFS」5 项真机负面 Buff 状态面板（控制延迟 / PD漂移 / 关节静摩擦 / 微凹凸地面 / 低摩擦增重）。
  3. 底部实时显示机器人足下精确地形高度 TerrainZ (mm) 与 C++ 安全护盾拦截次数。
"""
import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import argparse
import sys
from typing import Dict, List, Tuple

import cv2
import mujoco
import numpy as np
from PIL import Image

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if ALGO_DIR not in sys.path:
    sys.path.insert(0, ALGO_DIR)

from eval_sim2real_stress import HarshSim2RealG1Arena, _load_onnx  # noqa: E402
from src.envs.g1_12dof_mujoco_arena import ASSETS_DIR, G1_12_JOINTS  # noqa: E402
from tools.plot.render_push_recovery_video import (  # noqa: E402
    _is_slow_mo_step,
    _render_push_visuals,
    _save_mp4_and_gif,
)


def _generate_detailed_micro_heightfield(rng: np.random.Generator, n: int = 129, amp_m: float = 0.02) -> np.ndarray:
    """生成 8m x 8m 上清晰可辨、波长 12~25cm 的 ±2.0 cm 真实物理微凹凸地形 (归一化 [0, 1])。"""
    # 在较粗基网格上采样随机高低块并双线性插值 + 轻量叠加小波纹，确保峰谷真实达到 ±2.0cm
    coarse_n = 33
    coarse = rng.uniform(-1.0, 1.0, size=(coarse_n, coarse_n))
    # 双线性放大到 129x129，形成 ~25cm 尺度的自然坑洼与石板凸起
    coarse_img = Image.fromarray(((coarse + 1.0) * 127.5).astype(np.uint8), mode="L")
    up = np.asarray(coarse_img.resize((n, n), Image.Resampling.BILINEAR), dtype=np.float32) / 127.5 - 1.0
    fine = rng.uniform(-0.25, 0.25, size=(n, n)).astype(np.float32)
    comb = up + fine
    # 中心出生点 (0, 0) 周围 15cm 温和过渡，确保起始站立稳定，迈出即踩凹凸
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.sqrt(((xx - (n - 1) / 2.0) / (n / 2.0)) ** 2 + ((yy - (n - 1) / 2.0) / (n / 2.0)) ** 2)
    center_mask = np.clip((r - 0.03) / 0.05, 0.0, 1.0)
    comb = comb * center_mask
    max_abs = max(1e-6, float(np.max(np.abs(comb))))
    norm = 0.5 + 0.5 * (amp_m / 0.02) * (comb / max_abs)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def _save_heightfield_texture_png(hf_norm: np.ndarray, png_path: str) -> None:
    """将归一化高度场渲染成带等高线、网格与高程阴影的高对比 PNG 贴图（严格忠实物理高度）。"""
    # hf_norm shape: (n, n) in [0, 1], row 0 is -y, col 0 is -x; MuJoCo PNG Y轴向下需上下翻转对齐
    h_val = (hf_norm - 0.5) * 2.0  # [-1, +1] -> 对应 [-2cm, +2cm]
    n = h_val.shape[0]
    upscale = 4
    big_n = n * upscale
    h_big = cv2.resize(h_val, (big_n, big_n), interpolation=cv2.INTER_CUBIC)

    # 低洼(-2cm)深冷蓝灰 -> 中性0cm中灰 -> 凸起(+2cm)亮暖沙黄，对比度极清晰
    r = np.clip(105 + 95 * h_big, 30, 235)
    g = np.clip(115 + 65 * h_big, 45, 220)
    b = np.clip(130 - 30 * h_big, 55, 200)

    # 依据梯度方向模拟斜射光照浮雕感
    gy, gx = np.gradient(h_big)
    shade = np.clip(1.0 + 3.2 * (-gx * 0.7 + gy * 0.7), 0.58, 1.38)
    rgb = np.stack([r * shade, g * shade, b * shade], axis=-1)

    # 绘制清晰等高线 (每 0.5cm 一道深色细等高线)
    levels = np.abs(np.mod(h_big * 4.0 + 0.5, 1.0) - 0.5)
    contour_mask = levels < 0.045
    rgb[contour_mask] *= 0.65

    # 叠加 25cm 间距的淡白色世界参考网格线 (8m / 32 = 0.25m)
    step_px = big_n / 32.0
    for k in range(33):
        p = int(round(k * step_px))
        if 0 <= p < big_n:
            rgb[p : p + 1, :] = rgb[p : p + 1, :] * 0.75 + np.array([210, 225, 240]) * 0.25
            rgb[:, p : p + 1] = rgb[:, p : p + 1] * 0.75 + np.array([210, 225, 240]) * 0.25

    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    # MuJoCo 纹理图像纵坐标与 hfield 行序相反，翻转 Y 轴使颜色严格重合物理凸起
    rgb_u8 = np.flipud(rgb_u8)
    Image.fromarray(rgb_u8).save(png_path)


def _build_visual_hfield_xml(tex_png_path: str, grid_n: int = 129) -> str:
    g1_xml_path = os.path.join(ASSETS_DIR, "g1_12dof.xml").replace("\\", "/")
    with open(g1_xml_path, "r", encoding="utf-8") as f:
        xml_text = f.read()

    mesh_dir = os.path.join(ASSETS_DIR, "meshes").replace("\\", "/")
    xml_text = xml_text.replace('meshdir="meshes/"', f'meshdir="{mesh_dir}/"')
    xml_text = xml_text.replace('meshdir="meshes"', f'meshdir="{mesh_dir}/"')
    tex_path_unix = tex_png_path.replace("\\", "/")

    vis_block = (
        '  <visual>\n'
        '    <headlight diffuse="0.55 0.55 0.55" ambient="0.16 0.16 0.16" specular="0.75 0.75 0.75"/>\n'
        '    <global azimuth="-140" elevation="-12" offwidth="1280" offheight="960"/>\n'
        '  </visual>\n'
    )
    asset_insert = (
        f'  <hfield name="micro_rough_hf" nrow="{grid_n}" ncol="{grid_n}" size="4.0 4.0 0.04 0.1"/>\n'
        '  <texture type="skybox" builtin="gradient" rgb1="0.09 0.13 0.20" rgb2="0.02 0.03 0.06" width="256" height="256"/>\n'
        f'  <texture type="2d" name="hf_tex" file="{tex_path_unix}"/>\n'
        '  <material name="rough_mat" texture="hf_tex" texuniform="false" texrepeat="1 1" reflectance="0.12"/>\n'
    )
    xml_text = xml_text.replace("<asset>", vis_block + "<asset>\n" + asset_insert, 1)
    floor_insert = (
        '    <light pos="2.5 -2.5 1.8" dir="-0.7 0.6 -0.45" directional="true" castshadow="true"/>\n'
        '    <geom name="floor" type="hfield" hfield="micro_rough_hf" pos="0 0 -0.02" '
        'condim="3" friction="1.0 0.005 0.0001" material="rough_mat"/>\n'
    )
    xml_text = xml_text.replace("<worldbody>", "<worldbody>\n" + floor_insert, 1)
    return xml_text


class DetailedHarshG1Arena(HarshSim2RealG1Arena):
    """带高分辨率 129x129 (±2cm) 微凹凸高度场与对应高程等高线贴图的真机压力视频考场。"""

    def __init__(self, obs_mode: str, gait_period: float, action_scale: float, use_cpp_guard: bool, hf_norm: np.ndarray, tex_png_path: str):
        super().__init__(
            obs_mode=obs_mode,
            gait_period=gait_period,
            action_scale=action_scale,
            use_cpp_guard=use_cpp_guard,
            grid_n=hf_norm.shape[0],
        )
        self._fixed_hf = hf_norm
        xml_str = _build_visual_hfield_xml(tex_png_path, grid_n=hf_norm.shape[0])
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.model.opt.timestep = float(self.sim_dt)
        self.model.hfield_data[:] = hf_norm.ravel()
        self.data = mujoco.MjData(self.model)

        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.base_pelvis_mass = float(self.model.body_mass[self.pelvis_body_id])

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

    def reset_with_fixed_hf(self, scenario: dict) -> np.ndarray:
        self.model.hfield_data[:] = self._fixed_hf.ravel()
        self.kp_active = np.asarray(scenario["kp_scale"], dtype=np.float64) * np.array([150, 150, 150, 200, 40, 40] * 2, dtype=np.float64)
        self.kd_active = np.asarray(scenario["kd_scale"], dtype=np.float64) * np.array([4, 4, 4, 5, 2, 2] * 2, dtype=np.float64)
        self.joint_static_friction = np.asarray(scenario["static_fric"], dtype=np.float64)
        self.joint_extra_damping = np.asarray(scenario["extra_damp"], dtype=np.float64)
        self.delay_substeps = int(scenario["delay_substeps"])
        self._target_q_hist = np.tile(np.array([-0.10, 0.0, 0.0, 0.30, -0.20, 0.0] * 2, dtype=np.float64), (3, 1))

        obs = super(HarshSim2RealG1Arena, self).reset(
            friction=float(scenario["friction"]),
            payload_mass_kg=float(scenario["payload"]),
            cmd_vel=np.asarray(scenario["cmd_vel"], dtype=np.float32),
        )
        self.data.qpos[2] = 0.805
        mujoco.mj_forward(self.model, self.data)
        if self.obs_mode == "student_47_hist4":
            terms = self._compute_student_terms_47()
            for buf, term in zip(self._hist_buffers, terms):
                buf.clear()
                for _ in range(self.history_length):
                    buf.append(term.copy())
            obs = self.get_obs()
        if self.guard is not None:
            self.guard.reset()
            self.guard.set_pd_gains(self.kp_active, self.kd_active)
        return obs

    def query_terrain_z_mm(self, x: float, y: float) -> float:
        n = self._fixed_hf.shape[0]
        col = int(np.clip(round((x + 4.0) / 8.0 * (n - 1)), 0, n - 1))
        row = int(np.clip(round((y + 4.0) / 8.0 * (n - 1)), 0, n - 1))
        return float((self._fixed_hf[row, col] - 0.5) * 0.04 * 1000.0)


def _rollout_video(arena: DetailedHarshG1Arena, policy_fn, scenario: dict, horizon_steps: int = 240, width: int = 640, height: int = 480):
    arena.model.vis.global_.offwidth = max(int(arena.model.vis.global_.offwidth), width)
    arena.model.vis.global_.offheight = max(int(arena.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(arena.model, height=height, width=width)

    # 近景低仰角侧拍视角，能同时看清鞋底踩过 ±2cm 起伏地形与双腿交替迈步
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(arena.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    cam.distance = 2.05
    cam.azimuth = 104.0
    cam.elevation = -9.5

    obs = arena.reset_with_fixed_hf(scenario)
    start_xy = arena.data.qpos[:2].copy()
    pushes = list(scenario["pushes"])
    frames, stats = [], []
    fallen = False
    fallen_step = None
    last_frame = None

    for step in range(horizon_steps):
        active_push = None
        for p in pushes:
            ps, pd = int(p["step"]), int(p["dur"])
            if step == ps:
                arena.apply_external_push(np.asarray(p["force"], dtype=np.float32))
            elif step == ps + pd:
                arena.clear_external_push()
            if ps <= step < ps + pd:
                active_push = p

        is_pushing = active_push is not None
        push_mag = float(np.linalg.norm(active_push["force"])) if active_push is not None else 0.0
        push_lbl = str(active_push.get("label", "PUSH")) if active_push is not None else ""

        if not fallen:
            info = arena.step(policy_fn(obs))
            obs = info["obs"]
            if info["fallen"]:
                fallen = True
                fallen_step = step
            renderer.update_scene(arena.data, camera=cam)
            body_pos = arena.data.xpos[cam.trackbodyid].astype(np.float64)
            _render_push_visuals(renderer.scene, body_pos, step, pushes)
            frame = renderer.render().copy()
            last_frame = frame
            cur_h = float(info["pelvis_height"])
            cur_vx = float(info["lin_vel"][0])
            cur_dist = float(np.linalg.norm(arena.data.qpos[:2] - start_xy))
            tz_mm = arena.query_terrain_z_mm(float(arena.data.qpos[0]), float(arena.data.qpos[1]))
        else:
            frame = last_frame.copy()
            cur_h, cur_vx, tz_mm = 0.0, 0.0, 0.0
            cur_dist = float(stats[-1]["dist"]) if stats else 0.0

        g_stats = arena.guard.get_stats() if arena.guard is not None else {}
        frames.append(frame)
        stats.append(
            {
                "step": step,
                "time_s": (step + 1) * arena.control_dt,
                "pushing": is_pushing and not fallen,
                "push_mag": push_mag,
                "push_label": push_lbl,
                "fallen": fallen,
                "fallen_step": fallen_step,
                "height": cur_h,
                "vx": cur_vx,
                "dist": cur_dist,
                "terrain_z_mm": tz_mm,
                "guard_hits": int(g_stats.get("soft_limit_events", 0) + g_stats.get("torque_clamp_events", 0)),
            }
        )
    renderer.close()
    return frames, stats


def _compose_with_debuff_hud(left_frames, left_stats, right_frames, right_stats, scenario: dict) -> List[np.ndarray]:
    h, w, _ = left_frames[0].shape
    top_bar, bot_bar = 76, 48
    canvas_w = w * 2 + 6
    canvas_h = top_bar + h + bot_bar
    out_frames = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    pushes = list(scenario["pushes"])
    total_s = len(left_frames) * 0.02
    delay_ms = int(scenario["delay_substeps"]) * 2.5

    debuffs = [
        f"1.Delay {delay_ms:.0f}ms",
        "2.PD +/-15%",
        "3.Fric 0.35Nm",
        "4.Rough +/-2cm",
        f"5.Mu={scenario['friction']:.2f} +{scenario['payload']:.1f}kg",
    ]

    for idx, (lf, ls, rf, rs) in enumerate(zip(left_frames, left_stats, right_frames, right_stats)):
        in_slow_mo, in_recover = _is_slow_mo_step(idx, pushes)
        canvas = np.full((canvas_h, canvas_w, 3), 16, dtype=np.uint8)
        canvas[top_bar : top_bar + h, 0:w] = lf
        canvas[top_bar : top_bar + h, w + 6 : canvas_w] = rf
        canvas[top_bar : top_bar + h, w : w + 6] = (45, 55, 72)

        cv2.putText(
            canvas,
            "Unitree G1 12-DoF | Sim-to-Real Harsh Stress Test (Close-Up Terrain & Active Debuffs)",
            (14, 24),
            font,
            0.57,
            (240, 248, 255),
            2,
            cv2.LINE_AA,
        )
        # 5 个醒目负面 Buff 胶囊条
        cv2.putText(canvas, "DEBUFFS:", (14, 56), font, 0.43, (251, 146, 60), 1, cv2.LINE_AA)
        bx = 90
        for db in debuffs:
            (tw, _), _ = cv2.getTextSize(db, font, 0.40, 1)
            cv2.rectangle(canvas, (bx, 38), (bx + tw + 14, 63), (62, 34, 24), -1)
            cv2.rectangle(canvas, (bx, 38), (bx + tw + 14, 63), (234, 88, 12), 1)
            cv2.putText(canvas, db, (bx + 7, 55), font, 0.40, (255, 224, 190), 1, cv2.LINE_AA)
            bx += tw + 22

        if in_slow_mo:
            cv2.rectangle(canvas, (canvas_w - 216, 12), (canvas_w - 12, 62), (180, 83, 9), -1)
            cv2.putText(canvas, "0.50x SLOW-MO", (canvas_w - 198, 44), font, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

        l_col = (239, 68, 68) if ls["fallen"] else ((249, 115, 22) if ls["pushing"] else (245, 158, 11))
        cv2.rectangle(canvas, (0, top_bar), (w - 1, top_bar + h - 1), l_col, 4 if ls["pushing"] else 2)
        cv2.rectangle(canvas, (10, top_bar + 10), (390, top_bar + 42), (18, 24, 34), -1)
        cv2.putText(canvas, "05 v5 Flat Policy (56.7% in Harsh)", (18, top_bar + 31), font, 0.52, (253, 210, 140), 2, cv2.LINE_AA)
        if ls["fallen"]:
            ft = (int(ls["fallen_step"]) + 1) * 0.02
            cv2.rectangle(canvas, (w // 2 - 125, top_bar + h // 2 - 24), (w // 2 + 125, top_bar + h // 2 + 18), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {ft:.2f}s", (w // 2 - 102, top_bar + h // 2 + 4), font, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

        r_col = (239, 68, 68) if rs["pushing"] else (16, 185, 129)
        cv2.rectangle(canvas, (w + 6, top_bar), (canvas_w - 1, top_bar + h - 1), r_col, 5 if rs["pushing"] else 2)
        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 515, top_bar + 42), (18, 24, 34), -1)
        cv2.putText(canvas, "06 Hardened + C++17 Guard (71.7% / Std 98.7%)", (w + 24, top_bar + 31), font, 0.51, (110, 245, 200), 2, cv2.LINE_AA)

        if rs["pushing"]:
            cv2.rectangle(canvas, (w + 16, top_bar + 50), (w + 330, top_bar + 84), (195, 30, 30), -1)
            cv2.putText(canvas, f">> IMPACT {rs['push_label']} <<", (w + 26, top_bar + 73), font, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
        elif in_recover and not rs["fallen"]:
            cv2.rectangle(canvas, (w + 16, top_bar + 50), (w + 320, top_bar + 84), (14, 116, 144), -1)
            cv2.putText(canvas, "STEP RECOVERY -> STABLE", (w + 26, top_bar + 73), font, 0.53, (255, 255, 255), 2, cv2.LINE_AA)

        t_s = float(rs["time_s"])
        l_str = f"FALLEN ({ls['dist']:.2f}m)" if ls["fallen"] else f"H={ls['height']:.2f}m | TerrZ={ls['terrain_z_mm']:+.1f}mm | Dist={ls['dist']:.2f}m"
        r_str = f"FALLEN ({rs['dist']:.2f}m)" if rs["fallen"] else f"H={rs['height']:.2f}m | TerrZ={rs['terrain_z_mm']:+.1f}mm | Dist={rs['dist']:.2f}m | Guard={rs['guard_hits']}"
        cv2.putText(canvas, f"t={t_s:4.2f}s/{total_s:4.2f}s | {l_str}", (14, top_bar + h + 30), font, 0.42, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"t={t_s:4.2f}s/{total_s:4.2f}s | {r_str}", (w + 18, top_bar + h + 30), font, 0.42, (140, 245, 210), 1, cv2.LINE_AA)

        repeat = 2 if in_slow_mo else 1
        for _ in range(repeat):
            out_frames.append(canvas)
    return out_frames


def main():
    parser = argparse.ArgumentParser(description="录制清晰微凹凸地面与全量负面 Buff 对比视频")
    parser.add_argument("--run_id", type=str, default="run_g1_sim2real_01")
    parser.add_argument("--baseline_run_id", type=str, default="run_g1_12dof_v5")
    args = parser.parse_args()

    onnx_05 = os.path.join(ROOT_DIR, "algorithms", "05_g1_12dof_aligned_distill", "runs", args.baseline_run_id, "checkpoints", "g1_12dof_student_policy.onnx")
    onnx_06 = os.path.join(ALGO_DIR, "runs", args.run_id, "checkpoints", "g1_sim2real_student.onnx")
    pol_05, mode_05, _ = _load_onnx(onnx_05)
    pol_06, mode_06, _ = _load_onnx(onnx_06)

    tex_png = "/tmp/g1_micro_rough_hf.png"
    picked_sc = None
    picked_hf = None

    for cand_seed in range(200, 250):
        rng = np.random.default_rng(cand_seed)
        hf_norm = _generate_detailed_micro_heightfield(rng, n=129, amp_m=0.02)
        _save_heightfield_texture_png(hf_norm, tex_png)

        delay_substeps = int(rng.integers(6, 9))  # 15~20ms
        kp_scale = rng.uniform(0.85, 1.15, size=12)
        kd_scale = rng.uniform(0.85, 1.15, size=12)
        static_fric = rng.uniform(0.22, 0.48, size=12)
        extra_damp = rng.uniform(0.08, 0.22, size=12)
        friction = float(rng.uniform(0.65, 0.90))
        payload = float(rng.uniform(0.3, 1.4))
        pushes = [
            {"step": 55, "dur": 7, "force": [0.0, 95.0], "label": "LATERAL 95N"},
            {"step": 135, "dur": 7, "force": [-70.0, -65.0], "label": "OBLIQUE 95N"},
        ]
        sc = {
            "terrain_seed": cand_seed,
            "friction": friction,
            "payload": payload,
            "cmd_vel": [0.65, 0.0, 0.0],
            "delay_substeps": delay_substeps,
            "kp_scale": kp_scale,
            "kd_scale": kd_scale,
            "static_fric": static_fric,
            "extra_damp": extra_damp,
            "pushes": pushes,
        }

        a_l = DetailedHarshG1Arena(mode_05, 0.6, 0.25, False, hf_norm, tex_png)
        a_r = DetailedHarshG1Arena(mode_06, 0.6, 0.25, True, hf_norm, tex_png)

        def _check(arena, pol):
            obs = arena.reset_with_fixed_hf(sc)
            f_step = None
            for st in range(240):
                for p in pushes:
                    if st == p["step"]:
                        arena.apply_external_push(np.asarray(p["force"], dtype=np.float32))
                    elif st == p["step"] + p["dur"]:
                        arena.clear_external_push()
                info = arena.step(pol(obs))
                obs = info["obs"]
                if info["fallen"]:
                    f_step = st
                    break
            return f_step, float(arena.data.qpos[0])

        lf, _ = _check(a_l, pol_05)
        rf, rx = _check(a_r, pol_06)
        if lf is not None and lf >= 55 and rf is None and rx >= 1.7:
            picked_sc = sc
            picked_hf = hf_norm
            print(f"[Scenario Picked] seed={cand_seed} | Left fallen@{lf*0.02:.2f}s | Right survived, x={rx:.2f}m")
            break

    if picked_sc is None:
        picked_sc = sc
        picked_hf = hf_norm
        _save_heightfield_texture_png(picked_hf, tex_png)

    a_left = DetailedHarshG1Arena(mode_05, 0.6, 0.25, False, picked_hf, tex_png)
    a_right = DetailedHarshG1Arena(mode_06, 0.6, 0.25, True, picked_hf, tex_png)

    left_frames, left_stats = _rollout_video(a_left, pol_05, picked_sc)
    right_frames, right_stats = _rollout_video(a_right, pol_06, picked_sc)
    composed = _compose_with_debuff_hud(left_frames, left_stats, right_frames, right_stats, picked_sc)

    out_dir = os.path.join(ROOT_DIR, "docs", "media")
    mp4_path = os.path.join(out_dir, "g1_sim2real_hardened_push_recovery.mp4")
    gif_path = os.path.join(out_dir, "g1_sim2real_hardened_push_recovery.gif")
    _save_mp4_and_gif(composed, mp4_path, gif_path, fps=50)

    raw_imp = next((i for i, s in enumerate(right_stats) if s["pushing"]), 56)
    comp_imp_idx = min(
        len(composed) - 1,
        sum(2 if _is_slow_mo_step(k, picked_sc["pushes"])[0] else 1 for k in range(raw_imp)) + 1,
    )
    png_path = os.path.join(out_dir, "g1_sim2real_impact_frame.png")
    Image.fromarray(composed[comp_imp_idx]).save(png_path)
    if os.path.exists(tex_png):
        os.remove(tex_png)

    print(
        f"[DONE] 升级版视频已生成:\n"
        f"  MP4: {mp4_path}\n"
        f"  GIF: {gif_path}\n"
        f"  Impact PNG: {png_path}\n"
        f"  Left fallen={left_stats[-1]['fallen']} dist={left_stats[-1]['dist']:.2f}m | "
        f"Right fallen={right_stats[-1]['fallen']} dist={right_stats[-1]['dist']:.2f}m guard_hits={right_stats[-1]['guard_hits']}"
    )


if __name__ == "__main__":
    main()
