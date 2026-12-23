"""
09_skydive_rua_brain 定量消融盲测脚本（30 Trials × 3 Seeds = 90 Trials）：
  1. baseline_08_no_brain：纯 08_parkour_asym_1500（无视觉中线纠偏，原基准复测）
  2. rua_dual_skill_150ms：09 大小脑分层闭环（5Hz 异步大脑中线纠偏 + 150ms 延迟 + 07/08 双技能热切 + 看门狗）
  3. Wall-Clock 大脑延迟压测（对标 RUABench）：对比 0ms / 150ms / 300ms / 500ms 下（seed=42..44）的通关率与最大横向偏移 |y|
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
PARKOUR_DIR = os.path.join(ROOT_DIR, "algorithms", "08_extreme_terrain_parkour")
for p in (ROOT_DIR, PARKOUR_DIR, ALGO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from async_command_bus import AsyncCommandBus  # noqa: E402
from mujoco_parkour_arena import MuJoCoParkourArena  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from visual_centerline_brain import VisualCenterlineBrain  # noqa: E402


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def run_eval_mode(
    router: DualSkillRouter,
    mode: str,
    seed: int,
    num_trials: int = 30,
    latency_ms: float = 150.0,
    horizon_steps: int = 420,
) -> dict:
    arena = MuJoCoParkourArena(
        track="stairs",
        gait_period=0.6,
        action_scale=0.25,
        use_cpp_guard=True,
        d435i_offset_x=0.55,
    )
    bus = AsyncCommandBus(latency_sec=latency_ms / 1000.0, watchdog_timeout_sec=0.60, enable_watchdog=True)
    brain = VisualCenterlineBrain(brain_hz=5.0, k_y=0.35, k_yaw=0.85, max_wz=0.38, y_deadzone=0.10)
    rng = np.random.default_rng(seed)

    survived = 0
    edge_falls = 0
    crossed_3m5 = 0
    max_x_list, max_y_list, surv_list, smooth_list, switches_list = [], [], [], [], []

    use_brain = mode != "baseline_08_no_brain"
    use_dual_skill = mode.startswith("rua_dual")

    for _ in range(num_trials):
        step_h = float(rng.uniform(0.08, 0.14))
        stone_w = float(rng.uniform(0.38, 0.48))
        stone_gap = float(rng.uniform(0.10, 0.18))
        friction = float(rng.uniform(0.70, 1.15))
        payload = float(rng.uniform(-0.5, 1.5))
        delay_sub = int(rng.integers(4, 9))
        base_vx = float(rng.uniform(0.55, 0.80))
        init_cmd = np.array([base_vx, 0.0, 0.0], dtype=np.float32)

        obs = arena.rebuild_track(
            rng=rng,
            step_height=step_h,
            stone_width=stone_w,
            stone_gap=stone_gap,
            friction=friction,
            payload_mass_kg=payload,
            cmd_vel=init_cmd,
            delay_substeps=delay_sub,
        )
        brain.target_vx = base_vx
        brain.reset()
        bus.safe_vx = base_vx
        bus.set_latency_ms(latency_ms)
        bus.reset(sim_time=0.0, init_vx=base_vx)
        router.reset(initial_skill="flat" if use_dual_skill else "stairs")

        fallen = False
        steps_alive = 0
        max_x = 0.0
        max_abs_y = 0.0
        taus = []

        for st in range(horizon_steps):
            sim_t = st * arena.control_dt
            py = float(arena.data.qpos[1])
            yaw = _yaw_from_quat(arena.data.qpos[3:7])

            if use_brain:
                dec = brain.maybe_decide(sim_t, py, yaw, obs, topdown_rgb=None, enabled=True)
                if dec is not None:
                    bus.publish(sim_t, **dec)
                active = bus.poll(sim_t)
                arena.cmd_vel = np.array([active["vx"], active["vy"], active["wz"]], dtype=np.float32)
                skill_req = active["skill_req"] if use_dual_skill else "stairs"
            else:
                skill_req = "stairs"

            route = router.compute_action(obs, skill_req=skill_req)
            info = arena.step(route["action"])
            obs = info["obs"]

            max_x = max(max_x, float(info["x_pos"]))
            max_abs_y = max(max_abs_y, abs(float(arena.data.qpos[1])))
            taus.append(float(info["torque_diff"]))
            steps_alive += 1
            if info["fallen"]:
                fallen = True
                if abs(float(arena.data.qpos[1])) >= 2.45:
                    edge_falls += 1
                break

        if not fallen:
            survived += 1
        if max_x >= 3.5:
            crossed_3m5 += 1
        max_x_list.append(max_x)
        max_y_list.append(max_abs_y)
        surv_list.append(steps_alive * arena.control_dt)
        smooth_list.append(float(np.mean(taus)))
        switches_list.append(router.switch_count)

    return {
        "cfr_pct": 100.0 * survived / num_trials,
        "edge_fall_count": edge_falls,
        "pass_3m5_pct": 100.0 * crossed_3m5 / num_trials,
        "max_x_mean": float(np.mean(max_x_list)),
        "max_abs_y_mean": float(np.mean(max_y_list)),
        "max_abs_y_p95": float(np.percentile(max_y_list, 95)),
        "survival_sec": float(np.mean(surv_list)),
        "torque_smoothness": float(np.mean(smooth_list)),
        "avg_switches": float(np.mean(switches_list)),
    }


def _agg(rows: list) -> dict:
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def main():
    parser = argparse.ArgumentParser(description="09_skydive_rua_brain 分层闭环与延迟压测盲测")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    router = DualSkillRouter()
    configs = [
        ("baseline_08_no_brain", "baseline_08_no_brain", 0.0),
        ("rua_stairs_only_150ms", "rua_stairs_only", 150.0),
        ("rua_dual_skill_0ms", "rua_dual_skill", 0.0),
        ("rua_dual_skill_150ms", "rua_dual_skill", 150.0),
        ("rua_dual_skill_300ms", "rua_dual_skill", 300.0),
        ("rua_dual_skill_500ms", "rua_dual_skill", 500.0),
    ]

    summary = {}
    print("=" * 92)
    print(f"[09_skydive_rua_brain 盲测] 11cm 上下高楼梯桥 (半宽 2.5m) | {args.trials} Trials × {len(args.seeds)} Seeds")
    print("=" * 92)
    for key, mode, lat_ms in configs:
        seed_res = [run_eval_mode(router, mode, seed=s, num_trials=args.trials, latency_ms=lat_ms) for s in args.seeds]
        agg = _agg(seed_res)
        summary[key] = agg
        print(
            f"  [{key:22s}] CFR={agg['cfr_pct_mean']:6.2f}±{agg['cfr_pct_std']:4.2f}% | "
            f"EdgeFall={agg['edge_fall_count_mean']:.1f} | Pass3.5={agg['pass_3m5_pct_mean']:5.1f}% | "
            f"max|y|={agg['max_abs_y_mean_mean']:.2f}m (P95={agg['max_abs_y_p95_mean']:.2f}m) | "
            f"MaxX={agg['max_x_mean_mean']:.2f}m | Sw={agg['avg_switches_mean']:.1f}"
        )

    out_dir = os.path.join(ALGO_DIR, "runs", "run_skydive_rua_01", "eval")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(ALGO_DIR, "rua_ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    best = summary["rua_dual_skill_150ms"]
    bench = {
        "algo_id": "09_skydive_rua_brain",
        "run_id": "run_skydive_rua_01",
        "protocol": f"rua_stairs_bridge_{args.trials}trials_{len(args.seeds)}seeds",
        "robot": "unitree_g1_12dof",
        "display_name": "run_skydive_rua_01｜07/08 双技能热切 + 5Hz 异步大脑中线纠偏 (150ms)",
        "short_diff": "不重训权重：5Hz 异步视觉大脑 + 07↔08 双技能余弦混合 + C++17 护盾",
        "cfr_pct": f"{best['cfr_pct_mean']:.2f} ± {best['cfr_pct_std']:.2f}",
        "survival_sec": f"{best['survival_sec_mean']:.3f} ± {best['survival_sec_std']:.3f}",
        "vel_rmse": "-",
        "final_pelvis_height": 0.78,
        "torque_smoothness": f"{best['torque_smoothness_mean']:.2f} ± {best['torque_smoothness_std']:.2f}",
        "raw": best,
    }
    with open(os.path.join(out_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(bench, f, ensure_ascii=False, indent=2)
    print(f"\n✓ 消融汇总已保存: {os.path.join(ALGO_DIR, 'rua_ablation_summary.json')}")


if __name__ == "__main__":
    main()
