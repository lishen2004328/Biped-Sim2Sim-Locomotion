"""
录制真实多模态大模型驱动双足机器人 MuJoCo 同屏实景对比视频：
  左屏：walidboulanouar/freefall 官方 OpenAICompatibleProvider (qwen3-vl-plus 流式 JSON)
  右屏：DAGroup-PKU/PyRUA-Lean v0.1.0 范式 (qwen3-vl-plus 极简 robo.* + AST 白名单沙箱)
两者均在真实 Wall-Clock 异步延迟队列 + 50Hz RL 小脑 (07↔08) + 400Hz C++17 护盾下运行，
并在屏幕 HUD 实时叠加每次真实 VLM 调用的指令、延迟 (ms) 与 Token 数！
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import asyncio
import json
import math
import subprocess
import sys
import tempfile
import time

import cv2
import mujoco
import numpy as np
from PIL import Image

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
PARKOUR_DIR = os.path.join(ROOT_DIR, "algorithms", "08_extreme_terrain_parkour")
for p in (ROOT_DIR, PARKOUR_DIR, ALGO_DIR):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from async_command_bus import AsyncCommandBus  # noqa: E402
from mujoco_parkour_arena import MuJoCoParkourArena  # noqa: E402
from render_parkour_video import _draw_d435i_minimap  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from tools.plot.render_push_recovery_video import _save_mp4_and_gif  # noqa: E402

RUA_PYTHON = os.environ.get("RUA_PYTHON", "/root/miniconda3/envs/rua/bin/python")
HELPER_SCRIPT = os.path.join(ALGO_DIR, "vlm_once_helper.py")


def _load_env_file(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                if k.strip() and v.strip() and not os.environ.get(k.strip()):
                    os.environ[k.strip()] = v.strip().strip('"').strip("'")


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _make_dual_jpg(follow_rgb: np.ndarray, top_rgb: np.ndarray) -> bytes:
    f_r = cv2.resize(follow_rgb, (480, 360))
    t_r = cv2.resize(top_rgb, (480, 360))
    cat = np.hstack([f_r, t_r])
    cv2.line(cat, (720, 0), (720, 360), (255, 200, 80), 1)
    bgr = cv2.cvtColor(cat, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    return enc.tobytes() if ok else b""


def _call_vlm_subprocess(mode: str, jpg: bytes, user_text: str):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tf.write(jpg)
        tmp_p = tf.name
    try:
        out = subprocess.check_output([RUA_PYTHON, HELPER_SCRIPT, mode, tmp_p, user_text], text=True, timeout=30)
        d = json.loads(out.strip().splitlines()[-1])
        return d["cmd"], float(d["wall_ms"]), int(d["in_tok"]), int(d["out_tok"]), str(d["hud"])
    finally:
        if os.path.exists(tmp_p):
            os.remove(tmp_p)


def _rollout_real_vlm(mode: str, base_url: str, api_key: str, model: str, horizon: int = 380, call_every: int = 75):
    """mode: 'freefall' | 'pyrua' ; 每 call_every 步 (1.5s) 真正调用一次云端 VLM 并按实测延迟异步注入。"""
    arena = MuJoCoParkourArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    rng = np.random.default_rng(42)
    cmd0 = np.array([0.62, 0.0, 0.0], dtype=np.float32)
    obs = arena.rebuild_track(rng=rng, step_height=0.11, friction=0.92, payload_mass_kg=0.3, cmd_vel=cmd0, delay_substeps=5)
    router = DualSkillRouter()
    router.reset(initial_skill="flat")
    bus = AsyncCommandBus(latency_sec=0.15, watchdog_timeout_sec=3.0, safe_vx=0.60, enable_watchdog=True)
    bus.reset(sim_time=0.0, init_vx=0.62)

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
    cam_follow.distance = 2.85
    cam_follow.azimuth = 140.0
    cam_follow.elevation = -20.0

    cam_top = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_top)
    cam_top.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam_top.trackbodyid = arena.pelvis_body_id
    cam_top.distance = 5.2
    cam_top.azimuth = 180.0
    cam_top.elevation = -85.0

    frames, stats = [], []
    last_frame, last_top = None, None
    fallen, fallen_step = False, None
    hud_msg = "waiting VLM..."
    hud_lat = 0.0
    hud_tok = (0, 0)
    tot_in, tot_out, n_calls = 0, 0, 0

    for st in range(horizon):
        sim_t = st * arena.control_dt
        if not fallen:
            px, py = float(arena.data.qpos[0]), float(arena.data.qpos[1])
            yaw_r = _yaw(arena.data.qpos[3:7])

            renderer.update_scene(arena.data, camera=cam_follow, scene_option=opt)
            frame = renderer.render().copy()
            if st % 25 == 0 or last_top is None:
                renderer.update_scene(arena.data, camera=cam_top, scene_option=opt)
                last_top = renderer.render().copy()

            if st % call_every == 0:
                jpg = _make_dual_jpg(frame, last_top)
                utext = f"t={sim_t:.2f}s, x={px:.2f}m, y={py:.2f}m, yaw={math.degrees(yaw_r):.1f}deg, skill={router.active_skill}"
                try:
                    cmd, wall_ms, itok, otok, hud_msg = _call_vlm_subprocess(mode, jpg, utext)
                    hud_lat = wall_ms
                    hud_tok = (itok, otok)
                    tot_in += itok
                    tot_out += otok
                    n_calls += 1
                    bus.publish(
                        sim_t,
                        vx=float(cmd.get("vx", 0.62)),
                        vy=0.0,
                        wz=float(cmd.get("wz", 0.0)),
                        skill=str(cmd.get("skill", "auto")),
                        source=mode,
                        reason=hud_msg,
                        override_latency_sec=min(0.45, wall_ms / 1000.0),
                    )
                    print(f"[{mode:8s} t={sim_t:4.2f}s] wall={wall_ms:5.0f}ms tok=({itok},{otok}) | {hud_msg}")
                except Exception as exc:
                    print(f"[{mode:8s} t={sim_t:4.2f}s ERR] {exc}")

            active = bus.poll(sim_t)
            arena.cmd_vel = np.array([active["vx"], active["vy"], active["wz"]], dtype=np.float32)
            route = router.compute_action(obs, skill_req=str(active["skill_req"]))
            info = arena.step(route["action"])
            obs = info["obs"]
            if info["fallen"]:
                fallen = True
                fallen_step = st

            last_frame = frame
            frames.append(frame)
            stats.append({
                "t": sim_t,
                "x": float(info["x_pos"]),
                "y": float(arena.data.qpos[1]),
                "skill": str(route["skill"]),
                "scan": arena.last_d435i_scan.copy(),
                "hud_msg": hud_msg,
                "hud_lat": hud_lat,
                "hud_tok": hud_tok,
                "tot_tok": tot_in + tot_out,
                "fallen": fallen,
                "fallen_step": fallen_step,
                "top": last_top.copy(),
            })
        else:
            frames.append(last_frame.copy())
            stats.append({**stats[-1], "t": sim_t})

    print(f"[SUMMARY {mode}] calls={n_calls} total_in={tot_in} total_out={tot_out} final_x={stats[-1]['x']:.2f}m fallen={fallen}")
    return frames, stats


def main():
    _load_env_file(os.path.join(ALGO_DIR, ".env.local"))
    base_url = os.environ.get("RUA_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("RUA_API_KEY", "")
    model = os.environ.get("RUA_MODEL", "qwen3-vl-plus")
    if not base_url or not api_key:
        raise SystemExit("缺少 .env.local 中的 RUA_BASE_URL 或 RUA_API_KEY")

    lf, ls = _rollout_real_vlm("freefall", base_url, api_key, model, horizon=380, call_every=75)
    rf, rs = _rollout_real_vlm("pyrua", base_url, api_key, model, horizon=380, call_every=75)

    w, h = 640, 480
    top_bar, bot_bar = 60, 56
    cw, ch = w * 2 + 6, h + top_bar + bot_bar
    font = cv2.FONT_HERSHEY_SIMPLEX
    composed = []

    for i in range(len(lf)):
        s1, s2 = ls[i], rs[i]
        canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
        canvas[:, :] = (13, 18, 28)
        canvas[top_bar : top_bar + h, 0:w] = lf[i]
        canvas[top_bar : top_bar + h, w + 6 : cw] = rf[i]
        canvas[:, w : w + 6] = (72, 92, 118)

        cv2.putText(canvas, f"REAL VLM DUAL-BRAIN DEMO ({model}) | Freefall vs PyRUA-Lean on Unitree G1 12-DoF", (14, 24), font, 0.56, (240, 248, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Async Real Cloud API Calls (every 1.5s) + 50Hz RL Cerebellum (07<->08 ONNX) + 400Hz C++17 SafetyGuard", (14, 46), font, 0.42, (165, 200, 230), 1, cv2.LINE_AA)

        # 左屏标题与小图
        cv2.rectangle(canvas, (10, top_bar + 10), (390, top_bar + 40), (18, 24, 34), -1)
        sk1 = "08-STAIRS" if s1["skill"] == "stairs" else "07-FLAT"
        cv2.putText(canvas, f"Left: Freefall SSE [{sk1}]", (18, top_bar + 30), font, 0.48, (253, 210, 140), 2, cv2.LINE_AA)
        _draw_d435i_minimap(canvas, s1["scan"], w - 92, top_bar + 26)
        pip1 = cv2.resize(s1["top"], (104, 78))
        canvas[top_bar + 92 : top_bar + 170, w - 114 : w - 10] = pip1
        cv2.rectangle(canvas, (w - 114, top_bar + 92), (w - 10, top_bar + 170), (253, 210, 140), 1)

        # 右屏标题与小图
        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 430, top_bar + 40), (18, 24, 34), -1)
        sk2 = "08-STAIRS" if s2["skill"] == "stairs" else "07-FLAT"
        cv2.putText(canvas, f"Right: PyRUA-Lean AST [{sk2}]", (w + 24, top_bar + 30), font, 0.48, (110, 245, 200), 2, cv2.LINE_AA)
        _draw_d435i_minimap(canvas, s2["scan"], cw - 92, top_bar + 26)
        pip2 = cv2.resize(s2["top"], (104, 78))
        canvas[top_bar + 92 : top_bar + 170, cw - 114 : cw - 10] = pip2
        cv2.rectangle(canvas, (cw - 114, top_bar + 92), (cw - 10, top_bar + 170), (110, 245, 200), 1)

        t_s = float(s2["t"])
        cv2.putText(canvas, f"t={t_s:4.2f}s | X={s1['x']:.2f}m | lat={s1['hud_lat']:.0f}ms | tok={s1['hud_tok'][0]}+{s1['hud_tok'][1]} (sum={s1['tot_tok']})", (14, top_bar + h + 22), font, 0.40, (253, 210, 140), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"out: {s1['hud_msg']}", (14, top_bar + h + 44), font, 0.39, (220, 225, 235), 1, cv2.LINE_AA)

        cv2.putText(canvas, f"t={t_s:4.2f}s | X={s2['x']:.2f}m | lat={s2['hud_lat']:.0f}ms | tok={s2['hud_tok'][0]}+{s2['hud_tok'][1]} (sum={s2['tot_tok']})", (w + 18, top_bar + h + 22), font, 0.40, (110, 245, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"out: {s2['hud_msg']}", (w + 18, top_bar + h + 44), font, 0.39, (220, 245, 235), 1, cv2.LINE_AA)
        composed.append(canvas)

    out_prefix = os.path.join(ROOT_DIR, "docs", "media", "g1_real_vlm_freefall_vs_pyrua")
    _save_mp4_and_gif(composed, f"{out_prefix}.mp4", f"{out_prefix}.gif", fps=50)
    Image.fromarray(composed[min(len(composed) - 1, 240)]).save(f"{out_prefix}_frame.png")
    print(f"[DONE] Real VLM video saved: {out_prefix}.mp4")


if __name__ == "__main__":
    main()
