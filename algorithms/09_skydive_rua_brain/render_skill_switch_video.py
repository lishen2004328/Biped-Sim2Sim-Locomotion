"""
录制 07(平地抗推) ↔ 08(爬高楼梯) ↔ 07(平地抗推) 完整 20s 复合热切换实景对比视频：
  - 左屏：仅 07_FLAT（扛过第 1 波 95N 飞球，一上楼梯即摔倒）
  - 右屏：09 完整串级航向限幅 (target_yaw ∈ [-20°, +20°]) + 300ms 余弦平滑热切
    阶段 1 平地 95N 飞球侧推 (07) -> 上下 6 级高楼梯 (08) -> 切回平地扛第 2 波 90N 飞球斜推 (07)！
  - 内置 3D 飞入红球与 3D 橙红力箭头可视化，底部加厚留白零文字裁切，严格 |y|>=2.45m 出桥判负。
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
from skill_router import DualSkillRouter  # noqa: E402
from tools.plot.render_push_recovery_video import _save_mp4_and_gif  # noqa: E402
from visual_centerline_brain import VisualCenterlineBrain  # noqa: E402


def _add_push_visuals(scene: mujoco.MjvScene, pelvis_pos: np.ndarray, push_vec: np.ndarray, progress: float) -> None:
    """在 MuJoCo 场景中实时叠加飞入撞击红球与 3D 橙红力箭头（不参与物理碰撞）。"""
    f_norm = float(np.linalg.norm(push_vec))
    if f_norm < 1e-3:
        return
    f_dir = push_vec / f_norm
    # 1. 3D 推力箭头（从冲击侧指向骨盆中心）
    if scene.ngeom < scene.maxgeom:
        g = scene.geoms[scene.ngeom]
        p_to = pelvis_pos + np.array([0.0, 0.0, 0.08])
        p_from = p_to - f_dir * 0.85
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1.0, 0.25, 0.12, 0.95], dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.038, p_from, p_to)
        scene.ngeom += 1
    # 2. 飞入撞击红球（从 1.1m 外飞贴躯干）
    if scene.ngeom < scene.maxgeom:
        dist = max(0.22, 1.10 * (1.0 - min(1.0, progress)))
        ball_pos = pelvis_pos + np.array([0.0, 0.0, 0.10]) - f_dir * dist
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.16, 0.16, 0.16]), ball_pos, np.eye(3).ravel(), np.array([0.96, 0.18, 0.18, 0.96], dtype=np.float32))
        scene.ngeom += 1


def _rollout_composite(use_switch: bool, horizon: int = 980):
    arena = CompositeSwitchArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    obs = arena.rebuild_composite(step_height=0.095, friction=0.92, payload_kg=0.3, cmd_vel=np.array([0.65, 0.0, 0.0], dtype=np.float32), delay_substeps=5)
    router = DualSkillRouter(blend_steps=15, slope_enter_thresh=0.050, slope_exit_thresh=0.025, hysteresis_steps=10)
    router.reset(initial_skill="flat")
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
    cam.distance = 3.10
    cam.azimuth = 142.0
    cam.elevation = -20.0

    push1_done, push2_done = False, False
    push_start, push_until, push_vec = -10.0, -1.0, np.zeros(3)
    fallen, fallen_step = False, None
    last_frame = None
    frames, stats = [], []
    max_abs_yaw = 0.0

    for st in range(horizon):
        t = st * arena.control_dt
        if not fallen:
            px, py = float(arena.data.qpos[0]), float(arena.data.qpos[1])
            yaw_r = _yaw(arena.data.qpos[3:7])
            max_abs_yaw = max(max_abs_yaw, abs(math.degrees(yaw_r)))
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
                push_active = f"PUSH {int(np.linalg.norm(push_vec))}N!"
            else:
                arena.data.xfrc_applied[arena.pelvis_body_id, :3] = 0.0

            if use_switch:
                dec = brain.maybe_decide(t, py, yaw_r, obs, topdown_rgb=None, enabled=True)
                if dec is not None:
                    bus.publish(t, **dec)
                active = bus.poll(t)
                arena.cmd_vel = np.array([active["vx"], active["vy"], active["wz"]], dtype=np.float32)
                skill_req = active["skill_req"]
                wz_cmd = float(active["wz"])
            else:
                skill_req = "flat"
                wz_cmd = 0.0

            route = router.compute_action(obs, skill_req=skill_req)
            info = arena.step(route["action"])
            obs = info["obs"]
            if info["fallen"] or abs(float(arena.data.qpos[1])) >= 2.45:
                fallen = True
                fallen_step = st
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
                "yaw": math.degrees(yaw_r),
                "wz_cmd": wz_cmd,
                "skill": str(route["skill"]),
                "blending": bool(route["blending"]),
                "sw": int(route["switch_count"]),
                "push": push_active,
                "scan": arena.last_d435i_scan.copy(),
                "fallen": fallen,
                "fallen_step": fallen_step,
            })
        else:
            frames.append(last_frame.copy())
            stats.append({**stats[-1], "t": t, "push": ""})
    print(f"[{'09-SWITCH' if use_switch else '07-ONLY  '}] final_x={stats[-1]['x']:.2f}m y={stats[-1]['y']:+.2f}m max|yaw|={max_abs_yaw:.1f}deg sw={stats[-1]['sw']} fallen={fallen}")
    return frames, stats


def main():
    lf, ls = _rollout_composite(use_switch=False, horizon=980)
    rf, rs = _rollout_composite(use_switch=True, horizon=980)
    w, h = 640, 480
    top_bar, bot_bar = 60, 58
    cw, ch = w * 2 + 6, h + top_bar + bot_bar
    font = cv2.FONT_HERSHEY_SIMPLEX
    composed = []
    # 隔 2 帧采样 (25fps 流畅播放 19.6s 全流程)
    for i in range(0, len(lf), 2):
        s1, s2 = ls[i], rs[i]
        canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
        canvas[:, :] = (13, 18, 28)
        canvas[top_bar : top_bar + h, 0:w] = lf[i]
        canvas[top_bar : top_bar + h, w + 6 : cw] = rf[i]
        canvas[:, w : w + 6] = (72, 92, 118)

        cv2.putText(canvas, "Composite Track (19.6s): Flat+95N Push -> 6-Up/Down Stairs -> Flat+90N Push", (14, 24), font, 0.55, (240, 248, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Cascaded Yaw Clamp (+-20 deg) | 300ms Cosine Blend (07<->08<->07) | Strict |y|>=2.45m Fall Rule", (14, 46), font, 0.42, (165, 200, 230), 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (10, top_bar + 10), (290, top_bar + 40), (18, 24, 34), -1)
        cv2.putText(canvas, "Left: Locked 07-FLAT", (18, top_bar + 30), font, 0.48, (253, 210, 140), 2, cv2.LINE_AA)
        if s1["push"]:
            cv2.putText(canvas, s1["push"], (18, top_bar + 74), font, 0.65, (255, 80, 80), 2, cv2.LINE_AA)
        if s1["fallen"]:
            cv2.rectangle(canvas, (w // 2 - 115, top_bar + h // 2 - 20), (w // 2 + 115, top_bar + h // 2 + 20), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {s1['fallen_step']*0.02:.2f}s", (w // 2 - 96, top_bar + h // 2 + 6), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        sk_txt = "08-STAIRS" if s2["skill"] == "stairs" else "07-FLAT"
        sk_col = (110, 245, 200) if s2["skill"] == "stairs" else (120, 205, 255)
        bl_txt = " [BLEND]" if s2["blending"] else ""
        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 380, top_bar + 40), (18, 24, 34), -1)
        cv2.putText(canvas, f"Right: 09 [{sk_txt}]{bl_txt}", (w + 24, top_bar + 30), font, 0.48, sk_col, 2, cv2.LINE_AA)
        _draw_d435i_minimap(canvas, s2["scan"], cw - 92, top_bar + 26)
        if s2["push"]:
            cv2.putText(canvas, s2["push"], (w + 24, top_bar + 74), font, 0.65, (255, 80, 80), 2, cv2.LINE_AA)
        if s2["fallen"]:
            cv2.rectangle(canvas, (w + 6 + w // 2 - 115, top_bar + h // 2 - 20), (w + 6 + w // 2 + 115, top_bar + h // 2 + 20), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {s2['fallen_step']*0.02:.2f}s", (w + 6 + w // 2 - 96, top_bar + h // 2 + 6), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        t_s = float(s2["t"])
        cv2.putText(canvas, f"t={t_s:4.2f}s | X={s1['x']:.2f}m | Y={s1['y']:+.2f}m | fallen={s1['fallen']}", (14, top_bar + h + 26), font, 0.42, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"t={t_s:4.2f}s | X={s2['x']:.2f}m | Y={s2['y']:+.2f}m | yaw={s2['yaw']:+.1f}deg | sw={s2['sw']} | fallen={s2['fallen']}", (w + 18, top_bar + h + 26), font, 0.42, sk_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"wz_cmd={s2['wz_cmd']:+.2f} rad/s | cascaded clamp=+-20deg", (w + 18, top_bar + h + 46), font, 0.40, (170, 200, 220), 1, cv2.LINE_AA)
        composed.append(canvas)

    out_prefix = os.path.join(ROOT_DIR, "docs", "media", "g1_07_08_composite_switch")
    _save_mp4_and_gif(composed, f"{out_prefix}.mp4", f"{out_prefix}.gif", fps=25)
    Image.fromarray(composed[min(len(composed) - 1, 240)]).save(f"{out_prefix}_frame.png")
    print(f"[DONE] Saved {out_prefix}.mp4 ({len(composed)} frames @ 25fps)")


if __name__ == "__main__":
    main()
