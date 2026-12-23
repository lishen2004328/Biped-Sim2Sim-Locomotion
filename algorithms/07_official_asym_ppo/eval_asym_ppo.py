"""
07_official_asym_ppo Stage 3：标准黄金考场盲测 + 恶劣真机压力场同台对比
直接复用 06_sim2real_hardened 的 HarshSim2RealG1Arena 与 CppSafetyGuard，
在完全相同的 100-Trials × 3 Seeds [42, 43, 44] 协议下评测单阶段非对称 PPO。
"""
import argparse
import json
import os
import sys

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
ALGO06_DIR = os.path.join(ROOT_DIR, "algorithms", "06_sim2real_hardened")
for p in (ROOT_DIR, ALGO06_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from eval_sim2real_stress import (  # noqa: E402
    HarshSim2RealG1Arena,
    _agg,
    _load_onnx,
    run_harsh_seed_trials,
    run_standard_seed_trials,
)
from src.envs.g1_12dof_mujoco_arena import UnitreeG112DoFMuJoCoArena  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="07_official_asym_ppo 标准盲测与真机压力场评测")
    parser.add_argument("--run_id", type=str, default="run_g1_asym_ppo_01", help="07 Run ID")
    parser.add_argument("--trials", type=int, default=100, help="每个种子的测试次数")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="随机种子列表")
    args = parser.parse_args()

    run_dir = os.path.join(ALGO_DIR, "runs", args.run_id)
    onnx_07 = os.path.join(run_dir, "checkpoints", "g1_asym_ppo_actor.onnx")
    if not os.path.exists(onnx_07):
        raise FileNotFoundError(f"未找到非对称 PPO Actor ONNX: {onnx_07}")

    meta_path = os.path.join(run_dir, "run_meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    scale = float(meta.get("action_scale", 0.25))
    period = float(meta.get("gait_period", 0.6))
    pol_07, mode_07, dim_07 = _load_onnx(onnx_07)

    print("=" * 82)
    print(f"[Part A] 标准黄金基准考场 100-Trials 盲测: 07_official_asym_ppo ({args.run_id}, {dim_07}D)")
    print("=" * 82)
    std_arena = UnitreeG112DoFMuJoCoArena(obs_mode=mode_07, gait_period=period, action_scale=scale)
    std_seeds = []
    for s in args.seeds:
        r = run_standard_seed_trials(std_arena, pol_07, seed=s, num_trials=args.trials)
        std_seeds.append(r)
        print(f"  [Seed {s}] AsymPPO CFR={r['cfr_pct']:.1f}% Surv={r['survival_sec']:.2f}s VelRMSE={r['vel_rmse']:.3f}")
    std_agg = _agg(std_seeds)

    print("\n" + "=" * 82)
    print("[Part B] Sim-to-Real 恶劣真机压力考场对比 (10~25ms 延迟 + ±15% PD + 静摩擦 + ±2cm 凹凸)")
    print("=" * 82)
    harsh_results = {}
    for key, title, use_guard in [
        ("asym_ppo_no_guard", "07 非对称 PPO (无C++护盾)", False),
        ("asym_ppo_with_cpp_guard", "07 非对称 PPO + C++17 实时安全保护环", True),
    ]:
        h_arena = HarshSim2RealG1Arena(
            obs_mode=mode_07, gait_period=period, action_scale=scale, use_cpp_guard=use_guard
        )
        s_res = [run_harsh_seed_trials(h_arena, pol_07, seed=s, num_trials=args.trials) for s in args.seeds]
        agg = _agg(s_res)
        agg["title"] = title
        harsh_results[key] = agg
        print(
            f"  [{title}] CFR={agg['cfr_pct_mean']:.2f}±{agg['cfr_pct_std']:.2f}% "
            f"| Surv={agg['survival_sec_mean']:.3f}s | VelRMSE={agg['vel_rmse_mean']:.3f} "
            f"| Smooth={agg['torque_smoothness_mean']:.2f}"
        )

    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    summary = {
        "algo_id": "07_official_asym_ppo",
        "run_id": args.run_id,
        "robot": "unitree_g1_12dof",
        "protocol": f"g1_asym_ppo_188d_{args.trials}trials_{len(args.seeds)}seeds",
        "trials_per_seed": args.trials,
        "seeds": args.seeds,
        "cfr_pct": f"{std_agg['cfr_pct_mean']:.2f} ± {std_agg['cfr_pct_std']:.2f}",
        "survival_sec": f"{std_agg['survival_sec_mean']:.3f} ± {std_agg['survival_sec_std']:.3f}",
        "vel_rmse": f"{std_agg['vel_rmse_mean']:.3f} ± {std_agg['vel_rmse_std']:.3f}",
        "torque_smoothness": f"{std_agg['torque_smoothness_mean']:.2f} ± {std_agg['torque_smoothness_std']:.2f}",
        "final_pelvis_height": std_agg["final_pelvis_height_mean"],
        "asym_ppo_onnx": std_agg,
        "harsh_sim2real_benchmark": harsh_results,
    }
    out_json = os.path.join(eval_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n✓ 非对称 PPO 评测结果已写入: {out_json}")


if __name__ == "__main__":
    main()
