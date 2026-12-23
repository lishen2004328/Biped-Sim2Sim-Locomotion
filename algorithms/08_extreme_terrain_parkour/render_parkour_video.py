"""
录制 08_extreme_terrain_parkour 高楼梯 + 梅花桩 Sim-to-Sim 实景对比视频：
  左屏：两阶段特权蒸馏 (Teacher 239D -> Student 212D)
  右屏：单阶段端到端非对称 PPO (Actor 212D / Critic 239D)
同时在屏幕角落实时绘制 6×4 机载 D435i 前向局部深度感知栅格热图。
"""
import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import argparse
import sys
from typing import List

import cv2
import mujoco
import numpy as np
from PIL import Image

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
for p in (ROOT_DIR, ALGO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_parkour_sim2sim import _load_onnx  # noqa: E402
from mujoco_parkour_arena import MuJoCoParkourArena  # noqa: E402
from tools.plot.render_push_recovery_video import _save_mp4_and_gif  # noqa: E402


def _draw_d435i_minimap(canvas: np.ndarray, scan_24: np.ndarray, x0: int, y0: int) -> None:
    """将 24D D435i 前向深度栅格 (4行y × 6列x) 绘制为直观热图（越亮/越暖代表前方台阶高起，越暗蓝代表深坑）。"""
    grid = scan_24.reshape(4, 6)  # ordering='xy' -> shape=(len(y)=4, len(x)=6)
    cell = 13
    gw, gh = 6 * cell, 4 * cell
    cv2.rectangle(canvas, (x0 - 4, y0 - 18), (x0 + gw + 4, y0 + gh + 4), (16, 22, 32), -1)
    cv2.putText(canvas, "D435i 6x4", (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 220, 255), 1, cv2.LINE_AA)
    # 归一化 scan: 0.28=平地, <0.28=高台阶(暖橙), >0.28=深坑(深蓝)
    for r in range(4):
        for c in range(6):
            val = float(grid[3 - r, c])  # 上方对应 +y 左侧，右侧对应更远 +x
            # 映射到色阶
            elev = np.clip((0.28 - val) / 0.30, -1.0, 1.0)  # +1 高台阶, -1 深坑
            if elev >= 0:
                color = (int(90 + 160 * elev), int(140 + 70 * elev), int(140 - 80 * elev))  # RGB 偏暖橙
            else:
                k = -elev
                color = (int(70 - 45 * k), int(115 - 65 * k), int(140 + 80 * k))  # RGB 偏深蓝
            px0, py0 = x0 + c * cell, y0 + r * cell
            cv2.rectangle(canvas, (px0, py0), (px0 + cell - 1, py0 + cell - 1), color, -1)


def _rollout_track(arena: MuJoCoParkourArena, policy_fn, track_seed: int, step_h: float, stone_w: float, stone_gap: float, horizon: int = 450):
    rng = np.random.default_rng(track_seed)
    obs = arena.rebuild_track(
        rng=rng,
        step_height=step_h,
        stone_width=stone_w,
        stone_gap=stone_gap,
        friction=0.95,
        payload_mass_kg=0.3,
        cmd_vel=np.array([0.65, 0.0, 0.0], dtype=np.float32),
        delay_substeps=5,
    )
    width, height = 640, 480
    arena.model.vis.global_.offwidth = max(int(arena.model.vis.global_.offwidth), width)
    arena.model.vis.global_.offheight = max(int(arena.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(arena.model, height=height, width=width)
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[4] = 1  # 确保渲染 group=4 楼梯/梅花桩

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = arena.pelvis_body_id
    cam.distance = 2.65
    cam.azimuth = 128.0
    cam.elevation = -18.0

    frames, stats = [], []
    fallen = False
    fallen_step = None
    last_frame = None
    for step in range(horizon):
        if not fallen:
            info = arena.step(policy_fn(obs))
            obs = info["obs"]
            if info["fallen"]:
                fallen = True
                fallen_step = step
            renderer.update_scene(arena.data, camera=cam, scene_option=scene_opt)
            frame = renderer.render().copy()
            last_frame = frame
            x_pos = float(info["x_pos"])
            gz = float(info["ground_z"])
            rel_h = float(info["rel_height"])
        else:
            frame = last_frame.copy()
            x_pos = float(stats[-1]["x_pos"]) if stats else 0.0
            gz = float(stats[-1]["ground_z"]) if stats else 0.0
            rel_h = 0.0
        frames.append(frame)
        stats.append(
            {
                "time_s": (step + 1) * arena.control_dt,
                "fallen": fallen,
                "fallen_step": fallen_step,
                "x_pos": x_pos,
                "ground_z": gz,
                "rel_h": rel_h,
                "scan": arena.last_d435i_scan.copy(),
            }
        )
    renderer.close()
    return frames, stats


def render_one_track(
    track: str,
    title: str,
    pol_left,
    pol_right,
    seed: int,
    out_prefix: str,
    left_label: str = "Left: Two-Stage Distill (212D)",
    right_label: str = "Right: End-to-End AsymPPO (212D)",
    left_offset_x: float = 0.55,
    right_offset_x: float = 0.55,
    step_h: float = 0.11,
    horizon: int = 450,
):
    stone_w, stone_gap = 0.42, 0.13
    a_left = MuJoCoParkourArena(track=track, gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=left_offset_x)
    a_right = MuJoCoParkourArena(track=track, gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=right_offset_x)

    lf, ls = _rollout_track(a_left, pol_left, seed, step_h, stone_w, stone_gap, horizon=horizon)
    rf, rs = _rollout_track(a_right, pol_right, seed, step_h, stone_w, stone_gap, horizon=horizon)

    h, w, _ = lf[0].shape
    top_bar, bot_bar = 58, 44
    cw, ch = w * 2 + 6, top_bar + h + bot_bar
    font = cv2.FONT_HERSHEY_SIMPLEX
    composed: List[np.ndarray] = []

    for f1, s1, f2, s2 in zip(lf, ls, rf, rs):
        canvas = np.full((ch, cw, 3), 18, dtype=np.uint8)
        canvas[top_bar : top_bar + h, 0:w] = f1
        canvas[top_bar : top_bar + h, w + 6 : cw] = f2
        canvas[top_bar : top_bar + h, w : w + 6] = (45, 55, 72)

        cv2.putText(canvas, title, (14, 24), font, 0.58, (240, 248, 255), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "Deploy Obs=212D (188D Prop Hist4 + 24D Noisy D435i Forward Scan) | Delay=12.5ms | C++17 Guard",
            (14, 46),
            font,
            0.43,
            (165, 200, 230),
            1,
            cv2.LINE_AA,
        )

        cv2.rectangle(canvas, (10, top_bar + 10), (410, top_bar + 42), (18, 24, 34), -1)
        cv2.putText(canvas, left_label, (18, top_bar + 31), font, 0.49, (253, 210, 140), 2, cv2.LINE_AA)
        _draw_d435i_minimap(canvas, s1["scan"], w - 92, top_bar + 24)
        if s1["fallen"]:
            cv2.rectangle(canvas, (w // 2 - 115, top_bar + h // 2 - 22), (w // 2 + 115, top_bar + h // 2 + 18), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {s1['fallen_step']*0.02:.2f}s", (w // 2 - 96, top_bar + h // 2 + 4), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 430, top_bar + 42), (18, 24, 34), -1)
        cv2.putText(canvas, right_label, (w + 24, top_bar + 31), font, 0.49, (110, 245, 200), 2, cv2.LINE_AA)
        _draw_d435i_minimap(canvas, s2["scan"], cw - 92, top_bar + 24)
        if s2["fallen"]:
            cv2.rectangle(canvas, (w + 6 + w // 2 - 115, top_bar + h // 2 - 22), (w + 6 + w // 2 + 115, top_bar + h // 2 + 18), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {s2['fallen_step']*0.02:.2f}s", (w + 6 + w // 2 - 96, top_bar + h // 2 + 4), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        t_s = float(s2["time_s"])
        cv2.putText(canvas, f"t={t_s:4.2f}s | X={s1['x_pos']:.2f}m | GroundZ={s1['ground_z']:+.2f}m", (14, top_bar + h + 28), font, 0.43, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"t={t_s:4.2f}s | X={s2['x_pos']:.2f}m | GroundZ={s2['ground_z']:+.2f}m", (w + 18, top_bar + h + 28), font, 0.43, (140, 245, 210), 1, cv2.LINE_AA)
        composed.append(canvas)

    mp4_p = f"{out_prefix}.mp4"
    gif_p = f"{out_prefix}.gif"
    _save_mp4_and_gif(composed, mp4_p, gif_p, fps=50)
    mid_idx = min(len(composed) - 1, 240)
    Image.fromarray(composed[mid_idx]).save(f"{out_prefix}_frame.png")
    print(f"[DONE] {track}: MP4={mp4_p} | Left X={ls[-1]['x_pos']:.2f}m (fallen={ls[-1]['fallen']}) | Right X={rs[-1]['x_pos']:.2f}m (fallen={rs[-1]['fallen']})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asym_run_id", type=str, default="run_parkour_asym_ppo")
    parser.add_argument("--distill_run_id", type=str, default="run_parkour_distill")
    parser.add_argument("--stairs_focus_run_id", type=str, default="run_stairs_focus_asym_01")
    parser.add_argument("--stairs_focus_only", action="store_true")
    args = parser.parse_args()

    out_dir = os.path.join(ROOT_DIR, "docs", "media")
    if args.stairs_focus_only:
        p_old = os.path.join(ALGO_DIR, "runs", args.asym_run_id, "checkpoints", "g1_parkour_asym_ppo.onnx")
        p_new = os.path.join(ALGO_DIR, "runs", args.stairs_focus_run_id, "checkpoints", "g1_parkour_asym_ppo.onnx")
        render_one_track(
            "stairs",
            "Unitree G1 12-DoF | Up & Down 12.5cm Stairs (Before vs Stairs-Focus Upgrade)",
            _load_onnx(p_old),
            _load_onnx(p_new),
            44,
            os.path.join(out_dir, "g1_stairs_focus_compare"),
            left_label="Left: Base AsymPPO 800it",
            right_label="Right: Stairs-Focus 1250it (Yaw-Locked)",
            left_offset_x=0.55,
            right_offset_x=0.55,
            step_h=0.125,
            horizon=450,
        )
        return

    p_dist = os.path.join(ALGO_DIR, "runs", args.distill_run_id, "checkpoints", "g1_parkour_distill.onnx")
    p_asym = os.path.join(ALGO_DIR, "runs", args.asym_run_id, "checkpoints", "g1_parkour_asym_ppo.onnx")
    pol_dist = _load_onnx(p_dist)
    pol_asym = _load_onnx(p_asym)

    render_one_track("stairs", "Unitree G1 12-DoF | Up & Down 11cm Stairs (Sim-to-Sim MuJoCo)", pol_dist, pol_asym, 42, os.path.join(out_dir, "g1_parkour_stairs_compare"))
    render_one_track("stepping_stones", "Unitree G1 12-DoF | Stepping Stones over -35cm Pit (Sim-to-Sim MuJoCo)", pol_dist, pol_asym, 42, os.path.join(out_dir, "g1_parkour_stones_compare"))


if __name__ == "__main__":
    main()
