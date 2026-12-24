"""
录制 09 入楼偏航回正门控 全中文标注实景对比视频（19.6s @ 25fps）：
  - 左屏：旧版 09（大小脑 + 07/08 自动切换，无入楼偏航门控，易带着 +22° 切上楼）
  - 右屏：新版 09（大小脑 + 07/08 自动切换 + 入楼 ±6° 偏航回正门控，慢速摆正后再上楼）
严格遵循 AGENTS.md 第 8 条：所有标题、左右屏身份、推力/切换/跌倒水印与底栏一律使用简体中文（tools/plot/zh_overlay.py）。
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
from eval_skill_switch_arena import CompositeSwitchArena, _yaw  # noqa: E402
from render_parkour_video import _draw_d435i_minimap  # noqa: E402
from render_skill_switch_video import _add_push_visuals  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from tools.plot.render_push_recovery_video import _save_mp4_and_gif  # noqa: E402
from tools.plot.zh_overlay import draw_zh_texts  # noqa: E402
from visual_centerline_brain import VisualCenterlineBrain  # noqa: E402


def _rollout_side(use_gate: bool, horizon: int = 980):
    arena = CompositeSwitchArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    obs = arena.rebuild_composite(
        step_height=0.095,
        friction=0.92,
        payload_kg=0.3,
        cmd_vel=np.array([0.65, 0.0, 0.0], dtype=np.float32),
        delay_substeps=5,
    )
    router = DualSkillRouter(blend_steps=15, slope_enter_thresh=0.050, slope_exit_thresh=0.025, hysteresis_steps=10)
    router.reset(initial_skill="flat")
    bus = AsyncCommandBus(latency_sec=0.12, watchdog_timeout_sec=0.60, safe_vx=0.65)
    bus.reset(sim_time=0.0, init_vx=0.65)
    brain = VisualCenterlineBrain(
        brain_hz=5.0,
        target_vx=0.65,
        k_y=0.22,
        k_yaw=1.00,
        max_wz=0.38,
        y_deadzone=0.10,
        max_target_yaw_deg=20.0,
    )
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
    cam.distance = 3.10
    cam.azimuth = 142.0
    cam.elevation = -20.0

    push1_done, push2_done = False, False
    push_start, push_until, push_vec = -10.0, -1.0, np.zeros(3)
    gate_start_t = None
    sw_yaw_deg = None
    fallen, fallen_step = False, None
    fail_reason = ""
    last_frame = None
    frames, stats = [], []
    max_abs_yaw = 0.0

    for st in range(horizon):
        t = st * arena.control_dt
        if not fallen:
            px, py = float(arena.data.qpos[0]), float(arena.data.qpos[1])
            yaw_r = _yaw(arena.data.qpos[3:7])
            yaw_d = math.degrees(yaw_r)
            max_abs_yaw = max(max_abs_yaw, abs(yaw_d))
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

            scan_24 = obs[188:212]
            rough = float(max(np.std(scan_24), 0.35 * (np.max(scan_24) - np.min(scan_24))))
            holding_gate = False
            if use_gate and router.active_skill == "flat" and rough >= 0.0425 and px < 3.0:
                if abs(yaw_d) > 6.0 and rough < 0.095:
                    if gate_start_t is None:
                        gate_start_t = t
                    if (t - gate_start_t) < 2.0:
                        holding_gate = True
                else:
                    gate_start_t = None
            else:
                gate_start_t = None

            if holding_gate:
                wz_cmd = float(np.clip(2.20 * (0.0 - yaw_r), -0.60, 0.60))
                arena.cmd_vel = np.array([0.05, 0.0, wz_cmd], dtype=np.float32)
                skill_req = "flat"
            else:
                dec = brain.maybe_decide(t, py, yaw_r, obs, topdown_rgb=None, enabled=True)
                if dec is not None:
                    bus.publish(t, **dec)
                active = bus.poll(t)
                wz_cmd = float(active["wz"])
                arena.cmd_vel = np.array([active["vx"], active["vy"], wz_cmd], dtype=np.float32)
                skill_req = active["skill_req"]

            prev_sk = router.active_skill
            route = router.compute_action(obs, skill_req=skill_req)
            if sw_yaw_deg is None and prev_sk == "flat" and route["skill"] == "stairs":
                sw_yaw_deg = yaw_d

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
                "blending": bool(route["blending"]),
                "gating": holding_gate,
                "sw": int(route["switch_count"]),
                "push": push_active,
                "scan": arena.last_d435i_scan.copy(),
                "fallen": fallen,
                "fallen_step": fallen_step,
                "fail_reason": fail_reason,
                "sw_yaw": sw_yaw_deg,
            })
        else:
            frames.append(last_frame.copy())
            stats.append({**stats[-1], "t": t, "push": "", "gating": False})

    tag = "门控新版" if use_gate else "无门控旧版"
    sw_txt = f"{sw_yaw_deg:+.1f}°" if sw_yaw_deg is not None else "无"
    print(f"[{tag}] 终点X={stats[-1]['x']:.2f}m Y={stats[-1]['y']:+.2f}m 入楼偏航={sw_txt} 最大|yaw|={max_abs_yaw:.1f}° 切换={stats[-1]['sw']}次 fallen={fallen}({fail_reason})")
    return frames, stats


def main():
    lf, ls = _rollout_side(use_gate=False, horizon=980)
    rf, rs = _rollout_side(use_gate=True, horizon=980)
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

        # 左/右身份半透明深底框
        cv2.rectangle(canvas, (10, top_bar + 10), (430, top_bar + 44), (18, 24, 36), -1)
        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 485, top_bar + 44), (18, 24, 36), -1)
        _draw_d435i_minimap(canvas, s2["scan"], cw - 92, top_bar + 26)

        texts = [
            ((14, 10), "Unitree G1 复合多段热切换实景对比（19.6 秒）：平地 95N 横推 → 6 上/下高楼梯 → 平地 90N 斜推", 18, (240, 248, 255), True),
            ((14, 38), "左右均为「09 大小脑 + 07平地/08楼梯 双技能自动切换」 | 右侧新增：入楼 ±6° 偏航回正门控（盲测坠桥率 -88.9%）", 14, (170, 206, 236), False),
        ]

        sk1 = "08楼梯" if s1["skill"] == "stairs" else "07平地"
        c1 = (255, 205, 130) if s1["skill"] == "stairs" else (160, 210, 255)
        texts.append(((18, top_bar + 16), f"左屏：旧版 09（无门控 · 当前 [{sk1}]）", 16, c1, True))
        if s1["push"]:
            texts.append(((18, top_bar + 54), s1["push"], 22, (255, 86, 86), True))
        if s1["fallen"]:
            cv2.rectangle(canvas, (w // 2 - 125, top_bar + h // 2 - 22), (w // 2 + 125, top_bar + h // 2 + 22), (160, 24, 24), -1)
            texts.append(((w // 2 - 102, top_bar + h // 2 - 13), f"{s1['fail_reason']} @ {s1['fallen_step']*0.02:.2f} 秒", 20, (255, 255, 255), True))

        sk2 = "08楼梯" if s2["skill"] == "stairs" else "07平地"
        st_tag = " · 回正门控中" if s2["gating"] else (" · 平滑融合中" if s2["blending"] else "")
        c2 = (255, 224, 120) if s2["gating"] else ((110, 245, 200) if s2["skill"] == "stairs" else (130, 210, 255))
        texts.append(((w + 24, top_bar + 16), f"右屏：新版 09（含门控 · 当前 [{sk2}]{st_tag}）", 16, c2, True))
        if s2["push"]:
            texts.append(((w + 24, top_bar + 54), s2["push"], 22, (255, 86, 86), True))
        if s2["fallen"]:
            cv2.rectangle(canvas, (w + 6 + w // 2 - 125, top_bar + h // 2 - 22), (w + 6 + w // 2 + 125, top_bar + h // 2 + 22), (160, 24, 24), -1)
            texts.append(((w + 6 + w // 2 - 102, top_bar + h // 2 - 13), f"{s2['fail_reason']} @ {s2['fallen_step']*0.02:.2f} 秒", 20, (255, 255, 255), True))

        t_s = float(s2["t"])
        sw1_y = f"{s1['sw_yaw']:+.1f}°" if s1["sw_yaw"] is not None else "—"
        sw2_y = f"{s2['sw_yaw']:+.1f}°" if s2["sw_yaw"] is not None else "—"
        texts.extend([
            ((14, top_bar + h + 9), f"时间={t_s:4.2f}s | X={s1['x']:.2f}m | Y={s1['y']:+.2f}m | 偏航={s1['yaw']:+.1f}° | 切换={s1['sw']}次", 14, (226, 232, 240), False),
            ((14, top_bar + h + 33), f"入楼偏航={sw1_y} | 角速度指令={s1['wz_cmd']:+.2f} rad/s | {'已' + s1['fail_reason'] if s1['fallen'] else '运行正常'}", 13, (255, 200, 140), False),
            ((w + 18, top_bar + h + 9), f"时间={t_s:4.2f}s | X={s2['x']:.2f}m | Y={s2['y']:+.2f}m | 偏航={s2['yaw']:+.1f}° | 切换={s2['sw']}次", 14, c2, False),
            ((w + 18, top_bar + h + 33), f"入楼偏航={sw2_y} | 角速度指令={s2['wz_cmd']:+.2f} rad/s | {'已' + s2['fail_reason'] if s2['fallen'] else '运行正常'}", 13, (176, 214, 236), False),
        ])
        canvas = draw_zh_texts(canvas, texts)
        composed.append(canvas)

    out_prefix = os.path.join(ROOT_DIR, "docs", "media", "g1_07_08_yaw_gate_zh")
    _save_mp4_and_gif(composed, f"{out_prefix}.mp4", f"{out_prefix}.gif", fps=25)
    # 同时保存两张代表帧：t=2.8s 门控回正中、t=14.0s 下楼回平地/二推前
    Image.fromarray(composed[min(len(composed) - 1, 70)]).save(f"{out_prefix}_gate_frame.png")
    Image.fromarray(composed[min(len(composed) - 1, 350)]).save(f"{out_prefix}_frame.png")
    print(f"[完成] 已保存中文标注对比视频: {out_prefix}.mp4 ({len(composed)} 帧 @ 25fps)")


if __name__ == "__main__":
    main()
