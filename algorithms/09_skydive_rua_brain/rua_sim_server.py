"""
09_skydive_rua_brain 轻量 Web 实时画面流与异步 RUA 控制服务（默认端口 8091）
标准对外接口（兼容开源 Skydive / Freefall / PyRUA-Lean / 浏览器直连）：
  - GET  /                    可视化双视角操控大屏 (dashboard.html)
  - GET  /api/stream.mjpg     实时 MJPEG 双视角画面流（跟随 + 俯视 + D435i 6×4 热图）
  - GET  /api/frame.jpg       单帧 JPEG 快照（供外部 VLM/RUA Agent 低频抓帧）
  - GET  /api/state           遥测状态 JSON（位姿/偏航/技能/延迟/看门狗/指令时间线）
  - POST /api/brain_cmd       下发异步慢频指令（{vx, vy, wz, skill, reason} 或 {text}）
  - POST /api/config          热更新 {latency_ms, cv_brain_enabled, skill_override}
  - POST /api/push            一键施加飞球横推扰动（{force_n, dir_deg, duration_s}）
  - POST /api/reset           重置高楼梯赛道
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import argparse
import http.server
import json
import math
import socketserver
import sys
import threading
import time
from typing import Optional

import cv2
import mujoco
import numpy as np

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
PARKOUR_DIR = os.path.join(ROOT_DIR, "algorithms", "08_extreme_terrain_parkour")
for p in (ROOT_DIR, PARKOUR_DIR, ALGO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from async_command_bus import AsyncCommandBus  # noqa: E402
from mujoco_parkour_arena import MuJoCoParkourArena  # noqa: E402
from render_parkour_video import _draw_d435i_minimap  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from visual_centerline_brain import VisualCenterlineBrain, parse_natural_language_cmd  # noqa: E402


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class RuaSimRuntime:
    """后台 Wall-Clock 50Hz 物理仿真 + 400Hz C++ 护盾 + 5Hz 视觉大脑运行时。"""

    def __init__(self, latency_ms: float = 150.0, step_h: float = 0.11):
        self.step_h = float(step_h)
        self.arena = MuJoCoParkourArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
        self.router = DualSkillRouter()
        self.bus = AsyncCommandBus(latency_sec=latency_ms / 1000.0, watchdog_timeout_sec=0.60, safe_vx=0.62)
        self.brain = VisualCenterlineBrain(brain_hz=5.0, target_vx=0.64, k_y=0.35, k_yaw=0.85, max_wz=0.38, y_deadzone=0.10)

        self.cv_brain_enabled = True
        self.skill_override = "auto"
        self.auto_reset_on_fall = True
        self.sim_time = 0.0
        self.obs: Optional[np.ndarray] = None
        self.push_until = -1.0
        self.push_vec = np.zeros(3, dtype=np.float64)

        self._lock = threading.Lock()
        self._jpeg_bytes: bytes = b""
        self._state: dict = {"status": "initializing"}
        self._stop_evt = threading.Event()
        self._reset_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _reset_world(self) -> None:
        rng = np.random.default_rng(int(time.time() * 1000) % 100000)
        cmd0 = np.array([0.64, 0.0, 0.0], dtype=np.float32)
        self.obs = self.arena.rebuild_track(
            rng=rng,
            step_height=self.step_h,
            friction=0.92,
            payload_mass_kg=0.3,
            cmd_vel=cmd0,
            delay_substeps=5,
        )
        self.sim_time = 0.0
        self.push_until = -1.0
        self.push_vec[:] = 0.0
        self.router.reset(initial_skill="flat")
        self.bus.reset(sim_time=0.0, init_vx=0.64)
        self.brain.reset()
        self.brain.user_skill_override = self.skill_override

    def trigger_reset(self) -> None:
        self._reset_evt.set()

    def trigger_push(self, force_n: float = 90.0, dir_deg: float = 90.0, duration_s: float = 0.14) -> None:
        rad = math.radians(float(dir_deg))
        self.push_vec = np.array([force_n * math.cos(rad), force_n * math.sin(rad), 0.0], dtype=np.float64)
        self.push_until = self.sim_time + max(0.04, min(0.30, float(duration_s)))

    def publish_external_cmd(self, payload: dict) -> dict:
        with self._lock:
            cur_vx = float(self._state.get("cmd_vx", 0.64))
        if "text" in payload and str(payload["text"]).strip():
            parsed = parse_natural_language_cmd(str(payload["text"]), cur_vx=cur_vx)
            vx, vy, wz = float(parsed["vx"]), float(parsed["vy"]), float(parsed["wz"])
            skill = str(parsed["skill"])
            reason = str(parsed["reason"])
            source = "web_nl"
        else:
            vx = float(payload.get("vx", cur_vx))
            vy = float(payload.get("vy", 0.0))
            wz = float(payload.get("wz", 0.0))
            skill = str(payload.get("skill", self.skill_override))
            reason = str(payload.get("reason", "external_api"))[:60]
            source = str(payload.get("source", "external_rua"))[:24]
        if skill in ("flat", "stairs", "auto"):
            self.skill_override = skill
            self.brain.user_skill_override = skill
        cmd = self.bus.publish(self.sim_time, vx=vx, vy=vy, wz=wz, skill=skill, source=source, reason=reason)
        return {"ok": True, "deliver_at": round(cmd.deliver_at, 2), "vx": cmd.vx, "wz": cmd.wz, "skill": cmd.skill}

    def update_config(self, payload: dict) -> dict:
        if "latency_ms" in payload:
            self.bus.set_latency_ms(float(payload["latency_ms"]))
        if "cv_brain_enabled" in payload:
            self.cv_brain_enabled = bool(payload["cv_brain_enabled"])
        if "skill_override" in payload and payload["skill_override"] in ("auto", "flat", "stairs"):
            self.skill_override = str(payload["skill_override"])
            self.brain.user_skill_override = self.skill_override
        return {
            "latency_ms": round(self.bus.latency_sec * 1000.0, 1),
            "cv_brain_enabled": self.cv_brain_enabled,
            "skill_override": self.skill_override,
        }

    def get_jpeg(self) -> bytes:
        with self._lock:
            return self._jpeg_bytes

    def get_state(self) -> dict:
        with self._lock:
            st = dict(self._state)
        st["history"] = self.bus.recent_history(12)
        return st

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        self._reset_world()
        w, h = 480, 360
        self.arena.model.vis.global_.offwidth = max(int(self.arena.model.vis.global_.offwidth), w)
        self.arena.model.vis.global_.offheight = max(int(self.arena.model.vis.global_.offheight), h)
        renderer = mujoco.Renderer(self.arena.model, height=h, width=w)
        opt = mujoco.MjvOption()
        opt.geomgroup[4] = 1

        cam_follow = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam_follow)
        cam_follow.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam_follow.trackbodyid = self.arena.pelvis_body_id
        cam_follow.distance = 2.85
        cam_follow.azimuth = 142.0
        cam_follow.elevation = -20.0

        cam_top = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam_top)
        cam_top.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam_top.trackbodyid = self.arena.pelvis_body_id
        cam_top.distance = 5.2
        cam_top.azimuth = 180.0
        cam_top.elevation = -85.0

        last_top: Optional[np.ndarray] = None
        step_idx = 0
        while not self._stop_evt.is_set():
            t0 = time.time()
            if self._reset_evt.is_set():
                self._reset_evt.clear()
                self._reset_world()
                last_top = None
                step_idx = 0

            px, py, pz = [float(v) for v in self.arena.data.qpos[:3]]
            yaw_r = _yaw(self.arena.data.qpos[3:7])

            if self.cv_brain_enabled:
                dec = self.brain.maybe_decide(self.sim_time, py, yaw_r, self.obs, topdown_rgb=last_top, enabled=True)
                if dec is not None:
                    self.bus.publish(self.sim_time, **dec)

            active = self.bus.poll(self.sim_time)
            self.arena.cmd_vel = np.array([active["vx"], active["vy"], active["wz"]], dtype=np.float32)
            req_skill = self.skill_override if self.skill_override in ("flat", "stairs") else str(active["skill_req"])
            route = self.router.compute_action(self.obs, skill_req=req_skill)

            # 按需施加飞球水平推力
            if self.sim_time <= self.push_until:
                self.arena.data.xfrc_applied[self.arena.pelvis_body_id, :3] = self.push_vec
            else:
                self.arena.data.xfrc_applied[self.arena.pelvis_body_id, :3] = 0.0

            info = self.arena.step(route["action"])
            self.obs = info["obs"]
            self.sim_time += self.arena.control_dt
            step_idx += 1

            # 每 2 步更新一次画面（~25 FPS 流），每 10 步更新一次 5Hz 俯视大脑图
            if step_idx % 2 == 1 or not self._jpeg_bytes:
                renderer.update_scene(self.arena.data, camera=cam_follow, scene_option=opt)
                follow_rgb = renderer.render().copy()
                if step_idx % 10 == 1 or last_top is None:
                    renderer.update_scene(self.arena.data, camera=cam_top, scene_option=opt)
                    last_top = renderer.render().copy()
                canvas = np.hstack([follow_rgb, last_top])
                cv2.line(canvas, (w, 0), (w, h), (70, 90, 120), 2)
                cv2.line(canvas, (w + w // 2, 0), (w + w // 2, h), (255, 200, 80), 1)
                _draw_d435i_minimap(canvas, self.arena.last_d435i_scan, w - 92, 26)
                tag = "07-FLAT" if route["skill"] == "flat" else "08-STAIRS"
                cv2.putText(canvas, f"Follow Cam | {tag}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (110, 245, 200), 2, cv2.LINE_AA)
                cv2.putText(canvas, "Topdown Brain Cam (5Hz)", (w + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (253, 210, 140), 2, cv2.LINE_AA)
                bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
                ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with self._lock:
                        self._jpeg_bytes = enc.tobytes()

            with self._lock:
                self._state = {
                    "status": "fallen" if info["fallen"] else "running",
                    "sim_time": round(self.sim_time, 2),
                    "x": round(px, 2),
                    "y": round(py, 2),
                    "z": round(pz, 2),
                    "yaw_deg": round(math.degrees(yaw_r), 1),
                    "skill": route["skill"],
                    "blending": route["blending"],
                    "switch_count": route["switch_count"],
                    "roughness": route["roughness"],
                    "cmd_vx": round(float(active["vx"]), 2),
                    "cmd_wz": round(float(active["wz"]), 2),
                    "cmd_source": active["source"],
                    "latency_ms": round(self.bus.latency_sec * 1000.0, 0),
                    "is_stale": active["is_stale"],
                    "watchdog_triggers": self.bus.watchdog_triggers,
                    "cv_brain_enabled": self.cv_brain_enabled,
                    "skill_override": self.skill_override,
                }

            if info["fallen"] and self.auto_reset_on_fall:
                time.sleep(0.5)
                self._reset_world()
                last_top = None
            elif px > 7.2 and self.auto_reset_on_fall:
                self._reset_world()
                last_top = None
            else:
                dt = time.time() - t0
                if dt < 0.02:
                    time.sleep(0.02 - dt)


def make_handler(runtime: RuaSimRuntime):
    html_path = os.path.join(ALGO_DIR, "dashboard.html")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, data: dict, status: int = 200):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(html_path, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/state":
                self._send_json(runtime.get_state())
            elif path == "/api/frame.jpg":
                jpg = runtime.get_jpeg()
                if not jpg:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            elif path == "/api/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while True:
                        jpg = runtime.get_jpeg()
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self._send_json({"error": "not_found"}, status=404)

        def do_POST(self):
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                payload = {}
            if path == "/api/brain_cmd":
                self._send_json(runtime.publish_external_cmd(payload))
            elif path == "/api/config":
                self._send_json(runtime.update_config(payload))
            elif path == "/api/push":
                runtime.trigger_push(float(payload.get("force_n", 90.0)), float(payload.get("dir_deg", 90.0)), float(payload.get("duration_s", 0.14)))
                self._send_json({"ok": True})
            elif path == "/api/reset":
                runtime.trigger_reset()
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "not_found"}, status=404)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.environ.get("RUA_PORT", "8091")))
    parser.add_argument("--latency_ms", type=float, default=150.0)
    parser.add_argument("--headless_check", action="store_true", help="启动校验 JPEG 与 REST 接口后自动退出")
    args = parser.parse_args()

    runtime = RuaSimRuntime(latency_ms=args.latency_ms)
    runtime.start()
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("0.0.0.0", args.port), make_handler(runtime))

    if args.headless_check:
        import urllib.request
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        for _ in range(40):
            if runtime.get_jpeg():
                break
            time.sleep(0.15)
        st = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/state", timeout=5).read().decode("utf-8"))
        jpg = urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/frame.jpg", timeout=5).read()
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/api/brain_cmd",
            data=json.dumps({"text": "上楼梯往左纠偏"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))
        print(f"[PASS] 8091 Web 流校验通过 | jpg_bytes={len(jpg)} | state_skill={st.get('skill')} | api_res={res}")
        httpd.shutdown()
        runtime.stop()
        return

    print(f"[09 Skydive-RUA Brain] Web 实时控制台已启动 -> http://localhost:{args.port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        runtime.stop()


if __name__ == "__main__":
    main()
