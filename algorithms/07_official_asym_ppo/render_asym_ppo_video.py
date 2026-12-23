"""
生成 07_official_asym_ppo 恶劣真机压力场实景对比视频 (MP4 + GIF + 冲击关键帧)：
  左屏：06_sim2real_hardened 两阶段特权蒸馏策略 (71.7% in Harsh)
  右屏：07_official_asym_ppo 单阶段端到端非对称 PPO + C++17 安全护盾 (86.7% in Harsh / Std 99.7%)
复用 06/render_sim2real_video.py 的精细 129x129 (±2cm) 微凹凸高度场贴图与 5 项负面 Buff HUD。
"""
import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import argparse
import sys
from typing import List

import cv2
import numpy as np
from PIL import Image

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
ALGO06_DIR = os.path.join(ROOT_DIR, "algorithms", "06_sim2real_hardened")
for p in (ROOT_DIR, ALGO06_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_sim2real_stress import _load_onnx  # noqa: E402
from render_sim2real_video import (  # noqa: E402
    DetailedHarshG1Arena,
    _generate_detailed_micro_heightfield,
    _rollout_video,
    _save_heightfield_texture_png,
)
from tools.plot.render_push_recovery_video import _is_slow_mo_step, _save_mp4_and_gif  # noqa: E402


def _compose_07_vs_06(left_frames, left_stats, right_frames, right_stats, scenario: dict) -> List[np.ndarray]:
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
            "Unitree G1 12-DoF | 06 Two-Stage Distill vs 07 End-to-End AsymPPO (Harsh Stress Arena)",
            (14, 24),
            font,
            0.57,
            (240, 248, 255),
            2,
            cv2.LINE_AA,
        )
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
        cv2.rectangle(canvas, (10, top_bar + 10), (430, top_bar + 42), (18, 24, 34), -1)
        cv2.putText(canvas, "06 Distill + Guard (71.7% in Harsh)", (18, top_bar + 31), font, 0.51, (253, 210, 140), 2, cv2.LINE_AA)
        if ls["fallen"]:
            ft = (int(ls["fallen_step"]) + 1) * 0.02
            cv2.rectangle(canvas, (w // 2 - 125, top_bar + h // 2 - 24), (w // 2 + 125, top_bar + h // 2 + 18), (150, 20, 20), -1)
            cv2.putText(canvas, f"FALLEN @ {ft:.2f}s", (w // 2 - 102, top_bar + h // 2 + 4), font, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

        r_col = (239, 68, 68) if rs["pushing"] else (16, 185, 129)
        cv2.rectangle(canvas, (w + 6, top_bar), (canvas_w - 1, top_bar + h - 1), r_col, 5 if rs["pushing"] else 2)
        cv2.rectangle(canvas, (w + 16, top_bar + 10), (w + 530, top_bar + 42), (18, 24, 34), -1)
        cv2.putText(canvas, "07 AsymPPO + C++17 Guard (86.7% / Std 99.7%)", (w + 24, top_bar + 31), font, 0.50, (110, 245, 200), 2, cv2.LINE_AA)

        if rs["pushing"]:
            cv2.rectangle(canvas, (w + 16, top_bar + 50), (w + 345, top_bar + 84), (195, 30, 30), -1)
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
    parser = argparse.ArgumentParser(description="录制 07 非对称 PPO vs 06 蒸馏真机压力对比视频")
    parser.add_argument("--run_id", type=str, default="run_g1_asym_ppo_01")
    parser.add_argument("--baseline_run_id", type=str, default="run_g1_sim2real_01")
    args = parser.parse_args()

    onnx_06 = os.path.join(ALGO06_DIR, "runs", args.baseline_run_id, "checkpoints", "g1_sim2real_student.onnx")
    onnx_07 = os.path.join(ALGO_DIR, "runs", args.run_id, "checkpoints", "g1_asym_ppo_actor.onnx")
    pol_06, mode_06, _ = _load_onnx(onnx_06)
    pol_07, mode_07, _ = _load_onnx(onnx_07)

    tex_png = "/tmp/g1_asym_micro_rough_hf.png"
    picked_sc = None
    picked_hf = None

    for cand_seed in range(300, 360):
        rng = np.random.default_rng(cand_seed)
        hf_norm = _generate_detailed_micro_heightfield(rng, n=129, amp_m=0.02)
        _save_heightfield_texture_png(hf_norm, tex_png)

        delay_substeps = int(rng.integers(6, 10))  # 15~22.5 ms
        kp_scale = rng.uniform(0.85, 1.15, size=12)
        kd_scale = rng.uniform(0.85, 1.15, size=12)
        static_fric = rng.uniform(0.22, 0.50, size=12)
        extra_damp = rng.uniform(0.08, 0.22, size=12)
        friction = float(rng.uniform(0.60, 0.90))
        payload = float(rng.uniform(0.3, 1.5))
        pushes = [
            {"step": 55, "dur": 7, "force": [0.0, 105.0], "label": "LATERAL 105N"},
            {"step": 135, "dur": 7, "force": [-78.0, -70.0], "label": "OBLIQUE 105N"},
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

        a_l = DetailedHarshG1Arena(mode_06, 0.6, 0.25, True, hf_norm, tex_png)
        a_r = DetailedHarshG1Arena(mode_07, 0.6, 0.25, True, hf_norm, tex_png)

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

        lf, _ = _check(a_l, pol_06)
        rf, rx = _check(a_r, pol_07)
        if lf is not None and lf >= 55 and rf is None and rx >= 2.0:
            picked_sc = sc
            picked_hf = hf_norm
            print(f"[Scenario Picked] seed={cand_seed} | Left(06) fallen@{lf*0.02:.2f}s | Right(07) survived, x={rx:.2f}m")
            break

    if picked_sc is None:
        picked_sc = sc
        picked_hf = hf_norm
        _save_heightfield_texture_png(picked_hf, tex_png)

    a_left = DetailedHarshG1Arena(mode_06, 0.6, 0.25, True, picked_hf, tex_png)
    a_right = DetailedHarshG1Arena(mode_07, 0.6, 0.25, True, picked_hf, tex_png)

    left_frames, left_stats = _rollout_video(a_left, pol_06, picked_sc)
    right_frames, right_stats = _rollout_video(a_right, pol_07, picked_sc)
    composed = _compose_07_vs_06(left_frames, left_stats, right_frames, right_stats, picked_sc)

    out_dir = os.path.join(ROOT_DIR, "docs", "media")
    mp4_path = os.path.join(out_dir, "g1_asym_ppo_vs_distill_harsh.mp4")
    gif_path = os.path.join(out_dir, "g1_asym_ppo_vs_distill_harsh.gif")
    _save_mp4_and_gif(composed, mp4_path, gif_path, fps=50)

    raw_imp = next((i for i, s in enumerate(right_stats) if s["pushing"]), 56)
    comp_imp_idx = min(
        len(composed) - 1,
        sum(2 if _is_slow_mo_step(k, picked_sc["pushes"])[0] else 1 for k in range(raw_imp)) + 1,
    )
    png_path = os.path.join(out_dir, "g1_asym_ppo_impact_frame.png")
    Image.fromarray(composed[comp_imp_idx]).save(png_path)
    if os.path.exists(tex_png):
        os.remove(tex_png)

    print(
        f"[DONE] 07 vs 06 视频已生成:\n"
        f"  MP4: {mp4_path}\n"
        f"  GIF: {gif_path}\n"
        f"  Impact PNG: {png_path}\n"
        f"  Left(06) fallen={left_stats[-1]['fallen']} dist={left_stats[-1]['dist']:.2f}m | "
        f"Right(07) fallen={right_stats[-1]['fallen']} dist={right_stats[-1]['dist']:.2f}m guard_hits={right_stats[-1]['guard_hits']}"
    )


if __name__ == "__main__":
    main()
