"""
录制 10_parkour_sym_v21 (ck250) 复合多段热切换实景对比视频（19.6s @ 25fps，中文文件名规范）：
  输出：docs/media/10_复合热切_07接对称v21全桥扛双推.mp4
  - 左屏：09 大小脑 + 旧 08（run_parkour_asym_1500，无对称约束，左转失聪 2.3%）
  - 右屏：09 大小脑 + 新 10 对称版 v2.1 (ck250，82.5% 镜像转向，直桥高阶精修)
  全流程：平地 95N 飞球侧推 (07) -> 6 上+顶台+6 下高楼梯 (08/10) -> 终点平地 90N 飞球斜推 (07)！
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

from async_command_bus import AsyncCommandBus  # noqa: E402
from eval_skill_switch_arena import CompositeSwitchArena, _yaw  # noqa: E402
from render_parkour_video import _draw_d435i_minimap  # noqa: E402
from render_skill_switch_video import _add_push_visuals  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from tools.plot.render_push_recovery_video import _save_mp4_and_gif  # noqa: E402
from tools.plot.zh_overlay import draw_zh_texts  # noqa: E402
from visual_centerline_brain import VisualCenterlineBrain  # noqa: E402

OLD_08 = os.path.join(PARKOUR_DIR, "runs", "run_parkour_asym_1500", "checkpoints", "g1_parkour_asym_ppo.onnx")
NEW_V21 = os.path.join(ALGO_DIR, "runs", "run_parkour_sym_v21_polish", "checkpoints", "g1_parkour_sym_v21_ck250.onnx")


def _rollout(stairs_onnx: str, label: str, horizon: int = 980):
    arena = CompositeSwitchArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    obs = arena.rebuild_composite(0.095, 0.92, 0.3, np.array([0.65, 0.0, 0.0], dtype=np.float32), delay_substeps=5)
    router = DualSkillRouter(stairs_onnx=stairs_onnx, blend_steps=15, slope_enter_thresh=0.050, slope_exit_thresh=0.025, hysteresis_steps=10)
    router.reset("flat")
    bus = AsyncCommandBus(latency_sec=0.12, watchdog_timeout_sec=0.60, safe_vx=0.65)
    bus.reset(sim_time=0.0, init_vx=0.65)
    brain = VisualCenterlineBrain(brain_hz=5.0, target_vx=0.65, k_y=0.22, k_yaw=1.00, max_wz=0.38, y_deadzone=0.10, max_target_yaw_deg=20.0)
    brain.reset()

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
    cam.azimuth = 142.0
    cam.elevation = -20.0

    push1_done, push2_done = False, False
    push_start, push_until, push_vec = -10.0, -1.0, np.zeros(3)
    fallen, fallen_step, fail_reason = False, None, ""
    last_frame = None
    frames, stats = [], []
    max_abs_yaw, max_abs_y = 0.0, 0.0

    for st in range(horizon):
        t = st * arena.control_dt
        if not fallen:
            px, py = float(arena.data.qpos[0]), float(arena.data.qpos[1])
            yaw_r = _yaw(arena.data.qpos[3:7])
            yaw_d = math.degrees(yaw_r)
            max_abs_yaw = max(max_abs_yaw, abs(yaw_d))
            max_abs_y = max(max_abs_y, abs(py))
            push_active = ""
            if not push1_done and px >= 0.80:
                push1_done = True
                push_vec = np.array([0.0, 95.0, 0.0])
                push_start, push_until = t, t + 0.14
            if not push2_done and px >= 8.00:
                push2_done = True
                push_vec = np.array([-30.0, -90.0, 0.0])
                push_start, push_until = t, t + 0.14
            if t <= push_until:
                arena.data.xfrc_applied[arena.pelvis_body_id, :3] = push_vec
                push_active = f"外力冲击 {int(np.linalg.norm(push_vec))}N"
            else:
                arena.data.xfrc_applied[arena.pelvis_body_id, :3] = 0.0

            dec = brain.maybe_decide(t, py, yaw_r, obs, topdown_rgb=None, enabled=True)
            if dec is not None:
                bus.publish(t, **dec)
            active = bus.poll(t)
            wz_cmd = float(active["wz"])
            arena.cmd_vel = np.array([active["vx"], active["vy"], wz_cmd], dtype=np.float32)

            route = router.compute_action(obs, skill_req=active["skill_req"])
            info = arena.step(route["action"])
            obs = info["obs"]
            if info["fallen"] or abs(float(arena.data.qpos[1])) >= 2.45:
                fallen = True
                fallen_step = st
                fail_reason = "坠桥" if abs(float(arena.data.qpos[1])) >= 2.45 else "跌倒"

            renderer.update_scene(arena.data, camera=cam, scene_option=opt)
            if t <= push_until + 0.12:
                prog = (t - push_start) / max(0.01, (push_until - push_start))
                _add_push_visuals(renderer.scene, arena.data.qpos[:3].copy(), push_vec, prog)
            frame = renderer.render().copy()
            last_frame = frame
            frames.append(frame)
            stats.append({
                "t": t,
                "x": float(info["x_pos"]),
                "y": float(arena.data.qpos[1]),
                "yaw": yaw_d,
                "wz_cmd": wz_cmd,
                "skill": str(route["skill"]),
                "sw": int(route["switch_count"]),
                "push": push_active,
                "push2_done": push2_done,
                "scan": arena.last_d435i_scan.copy(),
                "fallen": fallen,
                "fallen_step": fallen_step,
                "fail_reason": fail_reason,
            })
        else:
            frames.append(last_frame.copy())
            stats.append({**stats[-1], "t": t, "push": ""})
    print(f"[{label}] 终点X={stats[-1]['x']:.2f}m Y={stats[-1]['y']:+.2f}m max|Y|={max_abs_y:.2f}m max|yaw|={max_abs_yaw:.1f}° 切换={stats[-1]['sw']}次 二推={push2_done} fallen={fallen}({fail_reason})")
    return frames, stats


def main():
    lf, ls = _rollout(OLD_08, "旧08+09大脑", horizon=980)
    rf, rs = _rollout(NEW_V21, "新10v2.1+09大脑", horizon=980)

    w, h = 640, 480
    top_bar, bot_bar = 66, 62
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
        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 480, top_bar + 42), (18, 24, 36), -1)
        _draw_d435i_minimap(canvas, s2["scan"], cw - 92, top_bar + 26)

        sk1 = "08楼梯" if s1["skill"] == "stairs" else "07平地"
        sk2 = "10对称楼梯" if s2["skill"] == "stairs" else "07平地"
        c2 = (110, 245, 200) if s2["skill"] == "stairs" else (130, 210, 255)
        texts = [
            ((14, 10), "Unitree G1 复合热切换巅峰对比（19.6 秒）：95N 横推 → 6 上/下高楼梯 → 90N 斜推", 18, (240, 248, 255), True),
            ((14, 38), "同用 09 大小脑 (5Hz 串级±20°) | 右屏将楼梯专家升级为 10 对称版 v2.1 (ck250)：盲测通关率 51.7% → 76.7%，坠桥清零", 14, (170, 206, 236), False),
            ((18, top_bar + 16), f"左屏：09 + 旧 08（无对称 · 当前 [{sk1}]）", 15, (255, 205, 130), True),
            ((w + 24, top_bar + 16), f"右屏：09 + 新 10 对称 v2.1（当前 [{sk2}]）", 15, c2, True),
            ((14, top_bar + h + 9), f"时间={s1['t']:4.2f}s | X={s1['x']:.2f}m | Y={s1['y']:+.2f}m | 偏航={s1['yaw']:+.1f}° | 切换={s1['sw']}次", 14, (226, 232, 240), False),
            ((14, top_bar + h + 33), f"角速度指令={s1['wz_cmd']:+.2f} rad/s | {'已'+s1['fail_reason'] if s1['fallen'] else '运行正常'}", 13, (255, 200, 140), False),
            ((w + 18, top_bar + h + 9), f"时间={s2['t']:4.2f}s | X={s2['x']:.2f}m | Y={s2['y']:+.2f}m | 偏航={s2['yaw']:+.1f}° | 切换={s2['sw']}次", 14, c2, False),
            ((w + 18, top_bar + h + 33), f"角速度指令={s2['wz_cmd']:+.2f} rad/s | {'已触发二推' if s2['push2_done'] else '未到二推区'} | {'已'+s2['fail_reason'] if s2['fallen'] else '运行正常'}", 13, (176, 214, 236), False),
        ]
        if s1["push"]:
            texts.append(((18, top_bar + 54), s1["push"], 22, (255, 86, 86), True))
        if s2["push"]:
            texts.append(((w + 24, top_bar + 54), s2["push"], 22, (255, 86, 86), True))
        if s1["fallen"]:
            cv2.rectangle(canvas, (w // 2 - 125, top_bar + h // 2 - 22), (w // 2 + 125, top_bar + h // 2 + 22), (160, 24, 24), -1)
            texts.append(((w // 2 - 102, top_bar + h // 2 - 13), f"{s1['fail_reason']} @ {s1['fallen_step']*0.02:.2f} 秒", 20, (255, 255, 255), True))
        if s2["fallen"]:
            cv2.rectangle(canvas, (w + 6 + w // 2 - 125, top_bar + h // 2 - 22), (w + 6 + w // 2 + 125, top_bar + h // 2 + 22), (160, 24, 24), -1)
            texts.append(((w + 6 + w // 2 - 102, top_bar + h // 2 - 13), f"{s2['fail_reason']} @ {s2['fallen_step']*0.02:.2f} 秒", 20, (255, 255, 255), True))

        canvas = draw_zh_texts(canvas, texts)
        composed.append(canvas)

    out_prefix = os.path.join(ROOT_DIR, "docs", "media", "10_复合热切_07接对称v21全桥扛双推")
    _save_mp4_and_gif(composed, f"{out_prefix}.mp4", f"{out_prefix}.gif", fps=25)
    Image.fromarray(composed[min(len(composed) - 1, 320)]).save(f"{out_prefix}_下楼帧.png")
    Image.fromarray(composed[min(len(composed) - 1, 440)]).save(f"{out_prefix}_终段帧.png")
    print(f"[完成] 已保存: {out_prefix}.mp4 ({len(composed)} 帧 @ 25fps)")


if __name__ == "__main__":
    main()
