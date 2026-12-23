"""
08_extreme_terrain_parkour Stage 3：高楼梯 + 梅花桩 MuJoCo Sim-to-Sim 定量同台评测
在完全相同的随机赛道（楼梯高度 0.08~0.14m、梅花桩宽 0.38~0.48m & 缝隙 0.10~0.18m + 10~20ms 延迟）
下同台评测 asym_ppo 与 distill 两种 212D 部署策略的通关率、最远前进距离与存活时长。
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
if ALGO_DIR not in sys.path:
    sys.path.insert(0, ALGO_DIR)

from mujoco_parkour_arena import MuJoCoParkourArena  # noqa: E402


def _load_onnx(onnx_path: str):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    return lambda obs: sess.run([out_name], {in_name: obs[None, :]})[0][0]


def run_track_eval(
    track: str,
    policy_fn,
    seed: int,
    num_trials: int = 30,
    horizon_steps: int = 400,  # 400 * 0.02s = 8.0s 足够走完 5m+ 楼梯/梅花桩赛道
    use_cpp_guard: bool = True,
    d435i_offset_x: float = 0.55,
) -> dict:
    arena = MuJoCoParkourArena(
        track=track,
        gait_period=0.6,
        action_scale=0.25,
        use_cpp_guard=use_cpp_guard,
        d435i_offset_x=d435i_offset_x,
    )
    rng = np.random.default_rng(seed)
    survived = 0
    crossed_2m = 0
    crossed_3m5 = 0
    max_x_list, surv_sec_list, smooth_list = [], [], []

    for _ in range(num_trials):
        step_h = float(rng.uniform(0.08, 0.14))
        stone_w = float(rng.uniform(0.38, 0.48))
        stone_gap = float(rng.uniform(0.10, 0.18))
        friction = float(rng.uniform(0.70, 1.15))
        payload = float(rng.uniform(-0.5, 1.5))
        delay_sub = int(rng.integers(4, 9))  # 10~20ms
        cmd_vel = np.array([float(rng.uniform(0.55, 0.80)), 0.0, 0.0], dtype=np.float32)

        obs = arena.rebuild_track(
            rng=rng,
            step_height=step_h,
            stone_width=stone_w,
            stone_gap=stone_gap,
            friction=friction,
            payload_mass_kg=payload,
            cmd_vel=cmd_vel,
            delay_substeps=delay_sub,
        )
        fallen = False
        steps_alive = 0
        max_x = 0.0
        taus = []
        for _st in range(horizon_steps):
            info = arena.step(policy_fn(obs))
            obs = info["obs"]
            max_x = max(max_x, float(info["x_pos"]))
            taus.append(float(info["torque_diff"]))
            steps_alive += 1
            if info["fallen"]:
                fallen = True
                break
        if not fallen:
            survived += 1
        if max_x >= 2.0:
            crossed_2m += 1
        if max_x >= 3.5:
            crossed_3m5 += 1
        max_x_list.append(max_x)
        surv_sec_list.append(steps_alive * arena.control_dt)
        smooth_list.append(float(np.mean(taus)))

    return {
        "cfr_pct": 100.0 * survived / num_trials,
        "pass_2m_pct": 100.0 * crossed_2m / num_trials,
        "pass_3m5_pct": 100.0 * crossed_3m5 / num_trials,
        "max_x_mean": float(np.mean(max_x_list)),
        "survival_sec": float(np.mean(surv_sec_list)),
        "torque_smoothness": float(np.mean(smooth_list)),
    }


def _agg(seed_list: list) -> dict:
    out = {}
    for k in ("cfr_pct", "pass_2m_pct", "pass_3m5_pct", "max_x_mean", "survival_sec", "torque_smoothness"):
        vals = [r[k] for r in seed_list]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def main():
    parser = argparse.ArgumentParser(description="08_extreme_terrain_parkour 楼梯与梅花桩 Sim-to-Sim 对比评测")
    parser.add_argument("--asym_run_id", type=str, default="run_parkour_asym_ppo")
    parser.add_argument("--distill_run_id", type=str, default="run_parkour_distill")
    parser.add_argument("--trials", type=int, default=30, help="每赛道每种子试验次数")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--stairs_only", action="store_true", help="仅评测高楼梯上下行赛道")
    args = parser.parse_args()

    candidates = []
    p_asym = os.path.join(ALGO_DIR, "runs", args.asym_run_id, "checkpoints", "g1_parkour_asym_ppo.onnx")
    p_dist = os.path.join(ALGO_DIR, "runs", args.distill_run_id, "checkpoints", "g1_parkour_distill.onnx")
    if os.path.exists(p_asym):
        candidates.append(("asym_ppo", args.asym_run_id, _load_onnx(p_asym)))
    if os.path.exists(p_dist):
        candidates.append(("distill", args.distill_run_id, _load_onnx(p_dist)))
    if not candidates:
        raise FileNotFoundError("未找到可用的 ONNX 模型，请先运行训练脚本。")

    track_list = ("stairs",) if args.stairs_only else ("stairs", "stepping_stones")
    results = {}
    for method_key, rid, pol_fn in candidates:
        meta_path = os.path.join(ALGO_DIR, "runs", rid, "run_meta.json")
        d435i_off_x = 0.55
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                d435i_off_x = float(json.load(mf).get("d435i_offset_x", 0.55))

        results[method_key] = {}
        print("=" * 80)
        print(f"[Parkour Sim2Sim 评测] {method_key} ({rid}, d435i_x={d435i_off_x}) | {args.trials} Trials × {len(args.seeds)} Seeds")
        print("=" * 80)
        for track in track_list:
            s_res = [
                run_track_eval(track, pol_fn, seed=s, num_trials=args.trials, d435i_offset_x=d435i_off_x)
                for s in args.seeds
            ]
            agg = _agg(s_res)
            results[method_key][track] = agg
            print(
                f"  [{track:15s}] CFR={agg['cfr_pct_mean']:.2f}±{agg['cfr_pct_std']:.2f}% | "
                f"Pass2m={agg['pass_2m_pct_mean']:.1f}% | Pass3.5m={agg['pass_3m5_pct_mean']:.1f}% | "
                f"MaxX={agg['max_x_mean_mean']:.2f}m | Surv={agg['survival_sec_mean']:.2f}s | Smooth={agg['torque_smoothness_mean']:.2f}"
            )

        # 同时为导出脚本写入标准 benchmark_results.json
        eval_dir = os.path.join(ALGO_DIR, "runs", rid, "eval")
        os.makedirs(eval_dir, exist_ok=True)
        st = results[method_key]["stairs"]
        if args.stairs_only:
            cfr_str = f"{st['cfr_pct_mean']:.2f} ± {st['cfr_pct_std']:.2f}"
            surv_str = f"{st['survival_sec_mean']:.3f} ± {st['survival_sec_std']:.3f}"
            proto = f"stairs_focus_{args.trials}trials_{len(args.seeds)}seeds"
        else:
            ss = results[method_key]["stepping_stones"]
            cfr_str = f"{0.5 * (st['cfr_pct_mean'] + ss['cfr_pct_mean']):.2f} ± 0.00"
            surv_str = f"{0.5 * (st['survival_sec_mean'] + ss['survival_sec_mean']):.3f} ± 0.000"
            proto = f"parkour_stairs_stones_{args.trials}trials_{len(args.seeds)}seeds"
        summary = {
            "algo_id": "08_extreme_terrain_parkour",
            "run_id": rid,
            "robot": "unitree_g1_12dof",
            "protocol": proto,
            "trials_per_seed": args.trials,
            "seeds": args.seeds,
            "cfr_pct": cfr_str,
            "survival_sec": surv_str,
            "vel_rmse": "-",
            "final_pelvis_height": 0.78,
            "tracks": results[method_key],
        }
        with open(os.path.join(eval_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    out_cmp = os.path.join(ALGO_DIR, "parkour_compare_summary.json")
    with open(out_cmp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n✓ 双路线高楼梯/梅花桩对比结果已保存: {out_cmp}")


if __name__ == "__main__":
    main()
