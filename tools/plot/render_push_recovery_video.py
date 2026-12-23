"""
生成 MuJoCo Sim-to-Sim 抗推力对比视频 (MP4 + GIF)：
左屏 Pure-PD 基线 vs 右屏 4 帧历史零特权蒸馏 ONNX 策略 (188D)。
场景设计：纯直行指令 (vx=0.65 m/s, vy=0, vyaw=0) + 两次不同方向飞入重球撞击脉冲 + 0.25x 慢动作回放，
同时呈现飞入撞击物、高对比 3D 力矢量箭头、地面冲击波光环、交替迈步与大跨步救回全过程。
"""
import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import argparse
import json
import subprocess
import sys
from typing import Callable, Dict, List, Tuple

import cv2
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.envs.g1_12dof_mujoco_arena import UnitreeG112DoFMuJoCoArena  # noqa: E402
from src.envs.t1_mujoco_arena import BoosterT1MuJoCoArena  # noqa: E402


def _add_scene_sphere(scene, pos: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    """在 MuJoCo 渲染场景中添加高对比度球体或扁平光环几何体。"""
    if scene.ngeom >= scene.maxgeom - 1:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius], dtype=np.float64),
        pos.astype(np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        rgba.astype(np.float32),
    )
    scene.ngeom += 1


def _add_scene_connector(scene, geom_type, width: float, p0: np.ndarray, p1: np.ndarray, rgba: np.ndarray) -> None:
    """在 MuJoCo 渲染场景中绘制 3D 箭头或圆柱连杆。"""
    if scene.ngeom >= scene.maxgeom - 1:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        geom_type,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        rgba.astype(np.float32),
    )
    mujoco.mjv_connector(g, geom_type, float(width), p0.astype(np.float64), p1.astype(np.float64))
    scene.ngeom += 1


def _render_push_visuals(scene, body_pos: np.ndarray, step: int, pushes: List[Dict[str, object]]) -> None:
    """绘制飞入撞击重锤、撞击瞬间 3D 外力箭头及地面警示环，确保外力来源肉眼清晰震撼。"""
    lead_steps = 18
    for p in pushes:
        p_start = int(p["step"])
        p_dur = int(p["dur"])
        p_end = p_start + p_dur
        f_xy = np.asarray(p["force"], dtype=np.float64)
        f_dir = np.array([f_xy[0], f_xy[1], 0.0], dtype=np.float64)
        f_unit = f_dir / max(1e-6, float(np.linalg.norm(f_dir)))
        hit_pt = body_pos + np.array([0.0, 0.0, 0.12], dtype=np.float64)

        # 1. 飞入前助跑轨迹（视觉提示即将被撞击）
        if p_start - lead_steps <= step < p_start:
            prog = (step - (p_start - lead_steps)) / float(lead_steps)
            dist = 1.65 * (1.0 - prog) + 0.28
            ball_pos = hit_pt - f_unit * dist
            _add_scene_sphere(scene, ball_pos, 0.105, np.array([1.0, 0.25, 0.10, 0.96]))
            tail_pt = ball_pos - f_unit * 0.45
            _add_scene_connector(
                scene, mujoco.mjtGeom.mjGEOM_ARROW, 0.025, tail_pt, ball_pos, np.array([1.0, 0.72, 0.15, 0.85])
            )
        # 2. 持续施力撞击期间：精致贴身重球 + 醒目黄色 3D 力箭头 + 贴地极薄冲击光盘（绝不遮挡双腿）
        elif p_start <= step < p_end:
            ball_pos = hit_pt - f_unit * 0.26
            _add_scene_sphere(scene, ball_pos, 0.11, np.array([1.0, 0.12, 0.12, 0.98]))
            arrow_start = hit_pt - f_unit * 1.15
            arrow_end = hit_pt - f_unit * 0.22
            _add_scene_connector(
                scene, mujoco.mjtGeom.mjGEOM_ARROW, 0.045, arrow_start, arrow_end, np.array([1.0, 0.85, 0.08, 0.98])
            )
            ring_pos = np.array([body_pos[0], body_pos[1], 0.01], dtype=np.float64)
            if scene.ngeom < scene.maxgeom - 1:
                g = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    g,
                    mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                    np.array([0.45, 0.45, 0.005], dtype=np.float64),
                    ring_pos,
                    np.eye(3, dtype=np.float64).ravel(),
                    np.array([1.0, 0.22, 0.12, 0.42], dtype=np.float32),
                )
                scene.ngeom += 1
        # 3. 撞击后重球弹回消散
        elif p_end <= step < p_end + 10:
            prog = (step - p_end) / 10.0
            ball_pos = hit_pt - f_unit * (0.30 + 1.1 * prog) + np.array([0.0, 0.0, 0.25 * prog])
            _add_scene_sphere(scene, ball_pos, 0.10 * (1.0 - 0.5 * prog), np.array([0.95, 0.3, 0.2, 0.85 - 0.7 * prog]))


def _rollout_frames(
    arena,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    trial_cfg: Dict[str, object],
    track_body_name: str,
    horizon_steps: int = 250,
    width: int = 640,
    height: int = 480,
) -> Tuple[List[np.ndarray], List[Dict[str, object]]]:
    """逐步仿真并离屏渲染跟随视角 RGB 帧与遥测信息（支持多段推力事件与飞入撞击视觉）。"""
    arena.model.vis.global_.offwidth = max(int(arena.model.vis.global_.offwidth), width)
    arena.model.vis.global_.offheight = max(int(arena.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(arena.model, height=height, width=width)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(arena.model, mujoco.mjtObj.mjOBJ_BODY, track_body_name)
    cam.distance = 2.65
    cam.azimuth = 115.0
    cam.elevation = -16.0

    obs = arena.reset(
        friction=float(trial_cfg["friction"]),
        payload_mass_kg=float(trial_cfg["payload"]),
        cmd_vel=np.asarray(trial_cfg["cmd_vel"], dtype=np.float32),
    )
    start_xy = arena.data.qpos[:2].copy()
    pushes = list(trial_cfg["pushes"])

    frames: List[np.ndarray] = []
    stats: List[Dict[str, object]] = []
    fallen = False
    fallen_step = None
    last_frame = None
    h_key = "trunk_height" if track_body_name == "Trunk" else "pelvis_height"

    for step in range(horizon_steps):
        active_push = None
        for p in pushes:
            ps_step = int(p["step"])
            ps_dur = int(p["dur"])
            if step == ps_step:
                arena.apply_external_push(np.asarray(p["force"], dtype=np.float32))
            elif step == ps_step + ps_dur:
                arena.clear_external_push()
            if ps_step <= step < ps_step + ps_dur:
                active_push = p

        is_pushing = active_push is not None
        push_mag_cur = float(np.linalg.norm(active_push["force"])) if active_push is not None else 0.0
        push_label_cur = str(active_push.get("label", "PUSH")) if active_push is not None else ""

        if not fallen:
            act = policy_fn(obs)
            info = arena.step(act)
            obs = info["obs"]
            if info["fallen"]:
                fallen = True
                fallen_step = step

            renderer.update_scene(arena.data, camera=cam)
            body_pos = arena.data.xpos[cam.trackbodyid].astype(np.float64)
            _render_push_visuals(renderer.scene, body_pos, step, pushes)

            frame = renderer.render().copy()
            last_frame = frame
            cur_h = float(info.get(h_key, info.get("pelvis_height", 0.0)))
            cur_vx = float(info["lin_vel"][0])
            cur_dist = float(np.linalg.norm(arena.data.qpos[:2] - start_xy))
        else:
            frame = last_frame.copy()
            cur_h = 0.0
            cur_vx = 0.0
            cur_dist = float(stats[-1]["dist"]) if stats else 0.0

        frames.append(frame)
        stats.append(
            {
                "step": step,
                "time_s": (step + 1) * arena.control_dt,
                "pushing": is_pushing and not fallen,
                "push_mag": push_mag_cur,
                "push_label": push_label_cur,
                "fallen": fallen,
                "fallen_step": fallen_step,
                "height": cur_h,
                "vx": cur_vx,
                "dist": cur_dist,
            }
        )

    renderer.close()
    return frames, stats


def _is_slow_mo_step(step: int, pushes: List[Dict[str, object]]) -> Tuple[bool, bool]:
    """返回 (是否处于慢放区间, 是否处于刚被推后救回阶段)。"""
    in_slow = False
    in_recover = False
    for p in pushes:
        ps = int(p["step"])
        pd = int(p["dur"])
        if ps - 14 <= step <= ps + pd + 30:
            in_slow = True
        if ps + pd <= step <= ps + pd + 32:
            in_recover = True
    return in_slow, in_recover


def _compose_side_by_side(
    pd_frames: List[np.ndarray],
    pd_stats: List[Dict[str, object]],
    ours_frames: List[np.ndarray],
    ours_stats: List[Dict[str, object]],
    title_text: str,
    trial_cfg: Dict[str, object],
    cfr_badge: str,
) -> List[np.ndarray]:
    """合成左右分屏 + 飞入撞击与救回阶段 0.25x 慢放的成品 RGB 帧序列。"""
    h, w, _ = pd_frames[0].shape
    top_bar = 56
    bot_bar = 44
    canvas_w = w * 2 + 6
    canvas_h = top_bar + h + bot_bar
    out_frames: List[np.ndarray] = []

    font = cv2.FONT_HERSHEY_SIMPLEX
    fric = float(trial_cfg["friction"])
    pay = float(trial_cfg["payload"])
    vx_cmd = float(trial_cfg["cmd_vel"][0])
    pushes = list(trial_cfg["pushes"])
    total_s = len(pd_frames) * 0.02

    for idx, (pf, ps, of, os_) in enumerate(zip(pd_frames, pd_stats, ours_frames, ours_stats)):
        in_slow_mo, in_recover = _is_slow_mo_step(idx, pushes)
        canvas = np.full((canvas_h, canvas_w, 3), 20, dtype=np.uint8)
        canvas[top_bar : top_bar + h, 0:w] = pf
        canvas[top_bar : top_bar + h, w + 6 : canvas_w] = of
        canvas[top_bar : top_bar + h, w : w + 6] = (45, 55, 72)

        cv2.putText(canvas, title_text, (16, 24), font, 0.62, (240, 248, 255), 2, cv2.LINE_AA)
        sub = (
            f"MuJoCo Straight Walk + Dual Impact Push | Friction={fric:.2f} | Payload={pay:+.2f}kg | "
            f"CmdVx={vx_cmd:.2f}m/s | Pushes=2x"
        )
        cv2.putText(canvas, sub, (16, 45), font, 0.44, (165, 200, 230), 1, cv2.LINE_AA)
        if in_slow_mo:
            cv2.rectangle(canvas, (canvas_w - 224, 10), (canvas_w - 14, 44), (180, 83, 9), -1)
            cv2.putText(canvas, "0.50x SLOW-MOTION", (canvas_w - 212, 33), font, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

        pd_color = (239, 68, 68) if ps["fallen"] else ((249, 115, 22) if ps["pushing"] else (245, 158, 11))
        cv2.rectangle(canvas, (0, top_bar), (w - 1, top_bar + h - 1), pd_color, 4 if ps["pushing"] else (3 if ps["fallen"] else 2))
        cv2.rectangle(canvas, (10, top_bar + 10), (295, top_bar + 42), (18, 24, 34), -1)
        cv2.putText(canvas, "Pure-PD Baseline (No RL)", (18, top_bar + 31), font, 0.54, (250, 220, 170), 2, cv2.LINE_AA)
        if ps["fallen"]:
            ft = (int(ps["fallen_step"]) + 1) * 0.02
            cv2.rectangle(canvas, (w // 2 - 120, top_bar + h // 2 - 24), (w // 2 + 120, top_bar + h // 2 + 18), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {ft:.2f}s", (w // 2 - 98, top_bar + h // 2 + 4), font, 0.70, (255, 255, 255), 2, cv2.LINE_AA)

        ours_color = (239, 68, 68) if os_["pushing"] else (16, 185, 129)
        cv2.rectangle(canvas, (w + 6, top_bar), (canvas_w - 1, top_bar + h - 1), ours_color, 5 if os_["pushing"] else 2)
        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 468, top_bar + 42), (18, 24, 34), -1)
        cv2.putText(canvas, f"Ours: 4-Frame Zero-Priv ONNX ({cfr_badge})", (w + 24, top_bar + 31), font, 0.53, (110, 245, 200), 2, cv2.LINE_AA)

        if os_["pushing"]:
            cv2.rectangle(canvas, (w + 16, top_bar + 50), (w + 390, top_bar + 84), (195, 30, 30), -1)
            cv2.putText(
                canvas,
                f">> IMPACT {os_['push_label']}: {os_['push_mag']:.0f} N <<",
                (w + 26, top_bar + 73),
                font,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        elif in_recover:
            cv2.rectangle(canvas, (w + 16, top_bar + 50), (w + 320, top_bar + 84), (14, 116, 144), -1)
            cv2.putText(canvas, "STEP RECOVERY -> STABLE", (w + 26, top_bar + 73), font, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

        t_s = float(os_["time_s"])
        pd_stat_str = "STATUS: FALLEN" if ps["fallen"] else f"H={ps['height']:.2f}m | Vx={ps['vx']:.2f}m/s"
        ours_stat_str = f"H={os_['height']:.2f}m | Vx={os_['vx']:.2f}m/s | Dist={os_['dist']:.2f}m"
        cv2.putText(canvas, f"t={t_s:4.2f}s/{total_s:4.2f}s | {pd_stat_str}", (16, top_bar + h + 28), font, 0.45, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"t={t_s:4.2f}s/{total_s:4.2f}s | {ours_stat_str}", (w + 20, top_bar + h + 28), font, 0.45, (140, 245, 210), 1, cv2.LINE_AA)

        repeat = 2 if in_slow_mo else 1
        for _ in range(repeat):
            out_frames.append(canvas)

    return out_frames


def _save_mp4_and_gif(frames_rgb: List[np.ndarray], mp4_path: str, gif_path: str, fps: int = 50) -> None:
    os.makedirs(os.path.dirname(mp4_path), exist_ok=True)
    raw_mp4 = mp4_path.replace(".mp4", ".raw.mp4")
    h, w, _ = frames_rgb[0].shape
    writer = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for fr in frames_rgb:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", raw_mp4, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4_path],
        check=True,
    )
    if os.path.exists(raw_mp4):
        os.remove(raw_mp4)

    pil_frames = []
    target_w = 800
    target_h = int(h * (target_w / w))
    for fr in frames_rgb[::2]:
        im = Image.fromarray(fr).resize((target_w, target_h), Image.Resampling.LANCZOS)
        pil_frames.append(im.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=40,
        loop=0,
        optimize=True,
    )


def render_robot_showcase(
    robot_tag: str,
    arena_cls,
    run_dir: str,
    onnx_name: str,
    track_body: str,
    title: str,
    cfr_badge: str,
    out_dir: str,
    push_mag_n: float = 115.0,
) -> Dict[str, object]:
    onnx_path = os.path.join(run_dir, "checkpoints", onnx_name)
    meta_path = os.path.join(run_dir, "run_meta.json")
    eval_path = os.path.join(run_dir, "eval", "benchmark_results.json")
    action_scale = 0.25
    gait_period = 0.8
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta_obj = json.load(mf)
            action_scale = float(meta_obj.get("action_scale", 0.25))
            gait_period = float(meta_obj.get("gait_period", 0.8))
    if os.path.exists(eval_path):
        with open(eval_path, "r", encoding="utf-8") as ef:
            cfr_raw = str(json.load(ef).get("cfr_pct", "")).split("±")[0].strip()
            if cfr_raw:
                cfr_badge = f"{float(cfr_raw):.1f}% CFR"

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_dim = int(in_meta.shape[1]) if len(in_meta.shape) > 1 and isinstance(in_meta.shape[1], int) else 47
    out_name = sess.get_outputs()[0].name
    obs_mode = "student_47_hist4" if in_dim == 188 else "student"

    trial_cfg = {
        "friction": 0.90,
        "payload": 0.50,
        "cmd_vel": np.array([0.65, 0.0, 0.0], dtype=np.float32),
        "pushes": [
            {
                "step": 65,
                "dur": 7,  # 0.14s 左侧强冲量横推 (对齐 100-Trials 极限脉冲)
                "force": np.array([0.0, push_mag_n], dtype=np.float32),
                "label": "#1 SIDE PUSH",
            },
            {
                "step": 155,
                "dur": 7,  # 0.14s 右前方二次斜推
                "force": np.array([-0.45 * push_mag_n, -0.88 * push_mag_n], dtype=np.float32),
                "label": "#2 OBLIQUE PUSH",
            },
        ],
    }

    arena_pd = arena_cls(obs_mode=obs_mode, gait_period=gait_period, action_scale=action_scale)
    arena_ours = arena_cls(obs_mode=obs_mode, gait_period=gait_period, action_scale=action_scale)

    pd_frames, pd_stats = _rollout_frames(
        arena_pd, lambda _o: np.zeros(arena_pd.num_actions, dtype=np.float32), trial_cfg, track_body, horizon_steps=250
    )
    ours_frames, ours_stats = _rollout_frames(
        arena_ours, lambda o: sess.run([out_name], {in_name: o[None, :]})[0][0], trial_cfg, track_body, horizon_steps=250
    )

    if ours_stats[-1]["fallen"]:
        raise RuntimeError(f"{robot_tag} 在演示推力 {push_mag_n}N 下跌倒，请检查策略或调整推力")

    pd_frames.extend([pd_frames[-1]] * 25)
    pd_stats.extend([pd_stats[-1]] * 25)
    ours_frames.extend([ours_frames[-1]] * 25)
    ours_stats.extend([ours_stats[-1]] * 25)

    composed = _compose_side_by_side(pd_frames, pd_stats, ours_frames, ours_stats, title, trial_cfg, cfr_badge)
    mp4_path = os.path.join(out_dir, f"{robot_tag}_push_recovery.mp4")
    gif_path = os.path.join(out_dir, f"{robot_tag}_push_recovery.gif")
    _save_mp4_and_gif(composed, mp4_path, gif_path, fps=50)

    # 精确计算第 1 次撞击最猛烈帧（step 70）在慢放序列中的下标
    impact_raw = int(trial_cfg["pushes"][0]["step"]) + 5
    impact_idx = 0
    for k in range(impact_raw):
        in_s, _ = _is_slow_mo_step(k, trial_cfg["pushes"])
        impact_idx += 2 if in_s else 1
    png_path = os.path.join(out_dir, f"{robot_tag}_impact_frame.png")
    Image.fromarray(composed[min(impact_idx, len(composed) - 1)]).save(png_path)

    return {
        "robot": robot_tag,
        "end_dist_m": round(float(ours_stats[-1]["dist"]), 2),
        "push_mag_n": push_mag_n,
        "mp4": mp4_path,
        "gif": gif_path,
        "png": png_path,
    }


def main():
    parser = argparse.ArgumentParser(description="渲染 Booster T1 与 Unitree G1 抗推倒对比视频")
    parser.add_argument("--out_dir", type=str, default=os.path.join(ROOT_DIR, "docs", "media"))
    parser.add_argument("--t1_run", type=str, default="run_t1_distill_v5")
    parser.add_argument("--g1_run", type=str, default="run_g1_12dof_v5")
    parser.add_argument("--t1_push_n", type=float, default=85.0)
    parser.add_argument("--g1_push_n", type=float, default=100.0)
    parser.add_argument("--only", type=str, default="all", choices=["all", "t1", "g1"])
    args = parser.parse_args()

    t1_dir = os.path.join(ROOT_DIR, "algorithms", "04_booster_t1_distill", "runs", args.t1_run)
    g1_dir = os.path.join(ROOT_DIR, "algorithms", "05_g1_12dof_aligned_distill", "runs", args.g1_run)

    if args.only in ("all", "t1"):
        res_t1 = render_robot_showcase(
            robot_tag="booster_t1",
            arena_cls=BoosterT1MuJoCoArena,
            run_dir=t1_dir,
            onnx_name="t1_student_policy.onnx",
            track_body="Trunk",
            title=f"Isaac Lab -> MuJoCo Sim-to-Sim | Booster T1 ({args.t1_run})",
            cfr_badge=args.t1_run,
            out_dir=args.out_dir,
            push_mag_n=args.t1_push_n,
        )
        print(f"[T1 渲染完成] Dist={res_t1['end_dist_m']}m (Push={res_t1['push_mag_n']}N) -> {res_t1['mp4']}")

    if args.only in ("all", "g1"):
        res_g1 = render_robot_showcase(
            robot_tag="unitree_g1_12dof",
            arena_cls=UnitreeG112DoFMuJoCoArena,
            run_dir=g1_dir,
            onnx_name="g1_12dof_student_policy.onnx",
            track_body="pelvis",
            title=f"Isaac Lab -> MuJoCo Sim-to-Sim | Unitree G1 ({args.g1_run})",
            cfr_badge=args.g1_run,
            out_dir=args.out_dir,
            push_mag_n=args.g1_push_n,
        )
        print(f"[G1 渲染完成] Dist={res_g1['end_dist_m']}m (Push={res_g1['push_mag_n']}N) -> {res_g1['mp4']}")


if __name__ == "__main__":
    main()
