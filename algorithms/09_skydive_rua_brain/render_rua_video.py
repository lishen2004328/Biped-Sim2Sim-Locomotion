"""
录制 09_skydive_rua_brain 同屏高清对比视频：
  左屏：纯 08_parkour_asym_1500（无高层大脑纠偏，易逐步偏航靠近/坠落桥侧）
  右屏：09_skydive_rua_brain（5Hz 俯视 RGB 视觉中线大脑 + 150ms 异步队列 + 07↔08 双技能热切 + C++17 护盾）
使用 seed=43 tr=25（原纯 08 会向 +Y 偏出 3.26m 坠崖的经典高难度场景），直观展示纠偏威力！
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import math
import sys

import cv2
import mujoco
import numpy as np
from PIL import Image

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
PARKOUR_DIR = os.path.join(ROOT_DIR, "algorithms", "08_extreme_terrain_parkour")
for p in (ROOT_DIR, PARKOUR_DIR, ALGO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from async_command_bus import AsyncCommandBus  # noqa: E402
from mujoco_parkour_arena import MuJoCoParkourArena  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from tools.plot.render_push_recovery_video import _save_mp4_and_gif  # noqa: E402
from visual_centerline_brain import VisualCenterlineBrain  # noqa: E402


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rollout_side(use_rua: bool, trial_seed: int = 43, step_h: float = 0.11, horizon: int = 420):
    arena = MuJoCoParkourArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    rng = np.random.default_rng(trial_seed)
    cmd0 = np.array([0.66, 0.0, 0.0], dtype=np.float32)
    obs = arena.rebuild_track(rng=rng, step_height=step_h, friction=0.90, payload_mass_kg=0.3, cmd_vel=cmd0, delay_substeps=5)
    router = DualSkillRouter()
    router.reset(initial_skill="flat" if use_rua else "stairs")
    bus = AsyncCommandBus(latency_sec=0.15, watchdog_timeout_sec=0.60, safe_vx=0.66)
    bus.reset(sim_time=0.0, init_vx=0.66)
    brain = VisualCenterlineBrain(brain_hz=5.0, target_vx=0.66, k_y=0.35, k_yaw=0.85, max_wz=0.38, y_deadzone=0.10)
    brain.reset()

    w, h = 640, 480
    arena.model.vis.global_.offwidth = max(int(arena.model.vis.global_.offwidth), w)
    arena.model.vis.global_.offheight = max(int(arena.model.vis.global_.offheight), h)
    renderer = mujoco.Renderer(arena.model, height=h, width=w)
    opt = mujoco.MjvOption()
    opt.geomgroup[4] = 1

    cam_follow = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_follow)
    cam_follow.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam_follow.trackbodyid = arena.pelvis_body_id
    cam_follow.distance = 2.90
    cam_follow.azimuth = 148.0
    cam_follow.elevation = -22.0

    cam_top = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_top)
    cam_top.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam_top.trackbodyid = arena.pelvis_body_id
    cam_top.distance = 5.2
    cam_top.azimuth = 180.0
    cam_top.elevation = -85.0

    frames, stats = [], []
    fallen = False
    fallen_step = None
    last_frame = None
    last_top = None
    wz_now = 0.0

    for st in range(horizon):
        sim_t = st * arena.control_dt
        if not fallen:
            px, py = float(arena.data.qpos[0]), float(arena.data.qpos[1])
            yaw_r = _yaw(arena.data.qpos[3:7])

            if use_rua:
                dec = brain.maybe_decide(sim_t, py, yaw_r, obs, topdown_rgb=last_top, enabled=True)
                if dec is not None:
                    bus.publish(sim_t, **dec)
                active = bus.poll(sim_t)
                wz_now = float(active["wz"])
                arena.cmd_vel = np.array([active["vx"], active["vy"], wz_now], dtype=np.float32)
                skill_req = active["skill_req"]
            else:
                skill_req = "stairs"

            route = router.compute_action(obs, skill_req=skill_req)
            info = arena.step(route["action"])
            obs = info["obs"]
            if info["fallen"]:
                fallen = True
                fallen_step = st

            renderer.update_scene(arena.data, camera=cam_follow, scene_option=opt)
            frame = renderer.render().copy()
            # 每 10 步刷新一次低频俯视 RGB 视觉帧（5 Hz 大脑视野）
            if use_rua and (st % 10 == 0 or last_top is None):
                renderer.update_scene(arena.data, camera=cam_top, scene_option=opt)
                last_top = renderer.render().copy()
            last_frame = frame
            stats.append({
                "x": float(info["x_pos"]),
                "y": float(arena.data.qpos[1]),
                "yaw": math.degrees(yaw_r),
                "wz": wz_now,
                "skill": str(route["skill"]),
                "blending": bool(route["blending"]),
                "fallen": fallen,
                "fallen_step": fallen_step,
                "t": sim_t,
                "sw": int(route["switch_count"]),
                "top": last_top,
            })
        else:
            frames.append(last_frame.copy())
            stats.append({**stats[-1], "t": sim_t})
            continue
        frames.append(frame)

    return frames, stats


def main():
    lf, ls = _rollout_side(use_rua=False, trial_seed=43, step_h=0.11, horizon=420)
    rf, rs = _rollout_side(use_rua=True, trial_seed=43, step_h=0.11, horizon=420)

    w, h = 640, 480
    top_bar, bot_bar = 58, 44
    cw, ch = w * 2 + 6, h + top_bar + bot_bar
    font = cv2.FONT_HERSHEY_SIMPLEX
    composed = []

    for i in range(len(lf)):
        s1, s2 = ls[i], rs[i]
        canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
        canvas[:, :] = (14, 18, 28)
        canvas[top_bar : top_bar + h, 0:w] = lf[i]
        canvas[top_bar : top_bar + h, w + 6 : cw] = rf[i]
        canvas[:, w : w + 6] = (70, 90, 115)

        cv2.putText(canvas, "Unitree G1 12-DoF | 09 Skydive-RUA Async Brain + 07/08 Dual-Skill Stairs (Sim-to-Sim)", (14, 24), font, 0.56, (240, 248, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Cerebellum=50Hz ONNX | Brain=5Hz Topdown Vision (150ms Async Latency) | Spine=400Hz C++17 Guard", (14, 46), font, 0.43, (165, 200, 230), 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (10, top_bar + 10), (370, top_bar + 40), (18, 24, 34), -1)
        cv2.putText(canvas, "Left: 08 Only (No Brain Yaw Fix)", (18, top_bar + 30), font, 0.48, (253, 210, 140), 2, cv2.LINE_AA)
        if s1["fallen"]:
            cv2.rectangle(canvas, (w // 2 - 115, top_bar + h // 2 - 20), (w // 2 + 115, top_bar + h // 2 + 20), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {s1['fallen_step']*0.02:.2f}s", (w // 2 - 96, top_bar + h // 2 + 6), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 430, top_bar + 40), (18, 24, 34), -1)
        sk_tag = "07-FLAT" if s2["skill"] == "flat" else "08-STAIRS"
        sk_col = (110, 245, 200) if s2["skill"] == "stairs" else (130, 200, 255)
        cv2.putText(canvas, f"Right: 09 RUA Brain [{sk_tag}]", (w + 24, top_bar + 30), font, 0.48, sk_col, 2, cv2.LINE_AA)

        # 右屏右上角叠加 5Hz 俯视大脑 RGB 视野缩略图
        if s2["top"] is not None:
            pip = cv2.resize(s2["top"], (128, 96))
            px0, py0 = cw - 140, top_bar + 12
            canvas[py0 : py0 + 96, px0 : px0 + 128] = pip
            cv2.rectangle(canvas, (px0, py0), (px0 + 128, py0 + 96), (110, 245, 200), 1)
            cv2.line(canvas, (px0 + 64, py0), (px0 + 64, py0 + 96), (255, 200, 80), 1)

        if s2["fallen"]:
            cv2.rectangle(canvas, (w + 6 + w // 2 - 115, top_bar + h // 2 - 20), (w + 6 + w // 2 + 115, top_bar + h // 2 + 20), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {s2['fallen_step']*0.02:.2f}s", (w + 6 + w // 2 - 96, top_bar + h // 2 + 6), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        t_s = float(s2["t"])
        cv2.putText(canvas, f"t={t_s:4.2f}s | X={s1['x']:.2f}m | Y={s1['y']:+.2f}m | yaw={s1['yaw']:+.1f}deg", (14, top_bar + h + 28), font, 0.43, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"t={t_s:4.2f}s | X={s2['x']:.2f}m | Y={s2['y']:+.2f}m | wz_cmd={s2['wz']:+.2f} | sw={s2['sw']}", (w + 18, top_bar + h + 28), font, 0.43, (140, 245, 210), 1, cv2.LINE_AA)
        composed.append(canvas)

    out_prefix = os.path.join(ROOT_DIR, "docs", "media", "g1_skydive_rua_compare")
    _save_mp4_and_gif(composed, f"{out_prefix}.mp4", f"{out_prefix}.gif", fps=50)
    Image.fromarray(composed[min(len(composed) - 1, 280)]).save(f"{out_prefix}_frame.png")
    print(f"[DONE] Left X={ls[-1]['x']:.2f}m Y={ls[-1]['y']:+.2f}m (fallen={ls[-1]['fallen']}) | Right X={rs[-1]['x']:.2f}m Y={rs[-1]['y']:+.2f}m (fallen={rs[-1]['fallen']}, sw={rs[-1]['sw']})")


if __name__ == "__main__":
    main()
