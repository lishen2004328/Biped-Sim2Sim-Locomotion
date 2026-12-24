"""
录制 10_parkour_sym_v2 对称版直桥楼梯 v2 实景对比视频（严格遵循 AGENTS.md 第 8 条中文命名）：
  输出文件：docs/media/10_直桥对称v2_对比旧08楼梯走直线.mp4
  - 左屏：旧 08（run_parkour_asym_1500，无镜像对称，无大脑，wz=0）
  - 右屏：新 10 对称版 v2（run_parkour_sym_v2_1500，含镜像对称+直桥悬崖+强偏航追踪，无大脑，wz=0）
直接对比纯策略在 6 上+顶台+6 下直桥楼梯（step_h=0.095m）上到底能不能“直直向前走”！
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
RUA_DIR = os.path.join(ROOT_DIR, "algorithms", "09_skydive_rua_brain")
for p in (ROOT_DIR, PARKOUR_DIR, RUA_DIR, ALGO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_skill_switch_arena import CompositeSwitchArena, _yaw  # noqa: E402
from render_parkour_video import _draw_d435i_minimap  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from tools.plot.render_push_recovery_video import _save_mp4_and_gif  # noqa: E402
from tools.plot.zh_overlay import draw_zh_texts  # noqa: E402

OLD_08_ONNX = os.path.join(PARKOUR_DIR, "runs", "run_parkour_asym_1500", "checkpoints", "g1_parkour_asym_ppo.onnx")
NEW_10_ONNX = os.path.join(ALGO_DIR, "runs", "run_parkour_sym_v2_1500", "checkpoints", "g1_parkour_sym_v2.onnx")


def _rollout_straight(stairs_onnx: str, label: str, horizon: int = 700):
    arena = CompositeSwitchArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    obs = arena.rebuild_composite(
        step_height=0.095,
        friction=0.92,
        payload_kg=0.0,
        cmd_vel=np.array([0.65, 0.0, 0.0], dtype=np.float32),
        delay_substeps=5,
    )
    router = DualSkillRouter(stairs_onnx=stairs_onnx, blend_steps=1)
    router.reset("stairs")

    w, h = 640, 480
    arena.model.vis.global_.offwidth = max(int(arena.model.vis.global_.offwidth), w)
    arena.model.vis.global_.offheight = max(int(arena.model.vis.global_.offheight), h)
    renderer = mujoco.Renderer(arena.model, height=h, width=w)
    opt = mujoco.MjvOption()
    opt.geomgroup[4] = 1
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = arena.pelvis_body_id
    cam.distance = 3.15
    cam.azimuth = 148.0
    cam.elevation = -20.0

    fallen, fallen_step, fail_reason = False, None, ""
    last_frame = None
    frames, stats = [], []
    max_abs_yaw, max_abs_y = 0.0, 0.0

    for st in range(horizon):
        t = st * arena.control_dt
        if not fallen:
            arena.cmd_vel = np.array([0.65, 0.0, 0.0], dtype=np.float32)
            route = router.compute_action(obs, skill_req="stairs")
            info = arena.step(route["action"])
            obs = info["obs"]
            py = float(arena.data.qpos[1])
            yaw_d = math.degrees(_yaw(arena.data.qpos[3:7]))
            max_abs_yaw = max(max_abs_yaw, abs(yaw_d))
            max_abs_y = max(max_abs_y, abs(py))
            if info["fallen"] or abs(py) >= 2.45:
                fallen = True
                fallen_step = st
                fail_reason = "坠桥" if abs(py) >= 2.45 else "跌倒"

            renderer.update_scene(arena.data, camera=cam, scene_option=opt)
            frame = renderer.render().copy()
            last_frame = frame
            frames.append(frame)
            stats.append({
                "t": t,
                "x": float(info["x_pos"]),
                "y": py,
                "yaw": yaw_d,
                "max_y": max_abs_y,
                "max_yaw": max_abs_yaw,
                "scan": arena.last_d435i_scan.copy(),
                "fallen": fallen,
                "fallen_step": fallen_step,
                "fail_reason": fail_reason,
            })
        else:
            frames.append(last_frame.copy())
            stats.append({**stats[-1], "t": t})
    print(f"[{label}] 终点X={stats[-1]['x']:.2f}m Y={stats[-1]['y']:+.2f}m max|Y|={max_abs_y:.2f}m max|yaw|={max_abs_yaw:.1f}° fallen={fallen}")
    return frames, stats


def main():
    lf, ls = _rollout_straight(OLD_08_ONNX, "旧08_无对称", horizon=700)
    rf, rs = _rollout_straight(NEW_10_ONNX, "新10_对称v2", horizon=700)

    w, h = 640, 480
    top_bar, bot_bar = 64, 58
    cw, ch = w * 2 + 6, h + top_bar + bot_bar
    composed = []

    for i in range(0, len(lf), 2):
        s1, s2 = ls[i], rs[i]
        canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
        canvas[:, :] = (13, 18, 28)
        canvas[top_bar : top_bar + h, 0:w] = lf[i]
        canvas[top_bar : top_bar + h, w + 6 : cw] = rf[i]
        canvas[:, w : w + 6] = (72, 92, 118)

        cv2.rectangle(canvas, (10, top_bar + 10), (430, top_bar + 42), (18, 24, 36), -1)
        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 460, top_bar + 42), (18, 24, 36), -1)
        _draw_d435i_minimap(canvas, s2["scan"], cw - 92, top_bar + 26)

        texts = [
            ((14, 10), "Unitree G1 纯策略直桥楼梯对比（14.0 秒 · 无推力 · 无大脑 · 指令 wz=0）", 18, (240, 248, 255), True),
            ((14, 36), "对比重点：是否加「左右镜像对称约束 + 直桥悬崖地形 + wz∈[-0.8,+0.8] + 强偏航追踪」", 14, (170, 206, 236), False),
            ((18, top_bar + 16), "左屏：旧 08（无对称 · 四面金字塔 · 纯策略）", 15, (255, 205, 130), True),
            ((w + 24, top_bar + 16), "右屏：新 10 对称版 v2（2×镜像+MirrorLoss · 纯策略）", 15, (110, 245, 200), True),
            ((14, top_bar + h + 8), f"时间={s1['t']:4.2f}s | X={s1['x']:.2f}m | Y={s1['y']:+.2f}m | 偏航={s1['yaw']:+.1f}°", 14, (226, 232, 240), False),
            ((14, top_bar + h + 32), f"全程最大侧偏 |Y|={s1['max_y']:.2f}m | 最大 |偏航|={s1['max_yaw']:.1f}° | {'已'+s1['fail_reason'] if s1['fallen'] else '运行正常'}", 13, (255, 200, 140), False),
            ((w + 18, top_bar + h + 8), f"时间={s2['t']:4.2f}s | X={s2['x']:.2f}m | Y={s2['y']:+.2f}m | 偏航={s2['yaw']:+.1f}°", 14, (110, 245, 200), False),
            ((w + 18, top_bar + h + 32), f"全程最大侧偏 |Y|={s2['max_y']:.2f}m | 最大 |偏航|={s2['max_yaw']:.1f}° | {'已'+s2['fail_reason'] if s2['fallen'] else '运行正常'}", 13, (170, 214, 236), False),
        ]
        if s1["fallen"]:
            cv2.rectangle(canvas, (w // 2 - 120, top_bar + h // 2 - 22), (w // 2 + 120, top_bar + h // 2 + 22), (160, 24, 24), -1)
            texts.append(((w // 2 - 96, top_bar + h // 2 - 12), f"{s1['fail_reason']} @ {s1['fallen_step']*0.02:.2f} 秒", 20, (255, 255, 255), True))
        if s2["fallen"]:
            cv2.rectangle(canvas, (w + 6 + w // 2 - 120, top_bar + h // 2 - 22), (w + 6 + w // 2 + 120, top_bar + h // 2 + 22), (160, 24, 24), -1)
            texts.append(((w + 6 + w // 2 - 96, top_bar + h // 2 - 12), f"{s2['fail_reason']} @ {s2['fallen_step']*0.02:.2f} 秒", 20, (255, 255, 255), True))

        canvas = draw_zh_texts(canvas, texts)
        composed.append(canvas)

    out_prefix = os.path.join(ROOT_DIR, "docs", "media", "10_直桥对称v2_对比旧08楼梯走直线")
    _save_mp4_and_gif(composed, f"{out_prefix}.mp4", f"{out_prefix}.gif", fps=25)
    Image.fromarray(composed[min(len(composed) - 1, 200)]).save(f"{out_prefix}_关键帧.png")
    print(f"[完成] 已保存: {out_prefix}.mp4 ({len(composed)} 帧 @ 25fps)")


if __name__ == "__main__":
    main()
