"""
02_mpc_baseline Stage 3：Unitree G1 官方 MuJoCo 100-Trials Sim-to-Sim 抗扰盲测
基于 LIPM/SRBD + OSQP 滚动时域 QP-MPC 基线控制器，严格对齐 00_baseline_biped_ppo 评测协议：
复用 run_seed_trials 与 aggregate_seeds，评估 100 Trials × 3 Seeds (μ ± σ)，
并将结果输出至 runs/<run_id>/eval/benchmark_results.json 与 runs/<run_id>/run_meta.json。
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import yaml

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if ALGO_DIR not in sys.path:
    sys.path.insert(0, ALGO_DIR)

from mpc_controller import G1QPMPCController, MPCConfig  # noqa: E402
from src.envs.g1_mujoco_arena import UnitreeG1MuJoCoArena  # noqa: E402


def _load_baseline_eval_helpers():
    """从 00_baseline_biped_ppo 动态加载标准 run_seed_trials 与 aggregate_seeds。"""
    helper_path = os.path.join(ROOT_DIR, "algorithms", "00_baseline_biped_ppo", "eval_g1_sim2sim.py")
    spec = importlib.util.spec_from_file_location("baseline_eval_g1_sim2sim", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载基线评测模块: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_seed_trials, module.aggregate_seeds


def _load_config(config_path: str) -> Dict[str, Any]:
    """读取算法目录 config.yaml 超参数与中文差异标注。"""
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main():
    parser = argparse.ArgumentParser(description="Unitree G1 MuJoCo QP-MPC 100-Trials Sim-to-Sim 抗扰盲测")
    parser.add_argument("--run_id", type=str, default="run_mpc_g1_01")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    cfg_dict = _load_config(os.path.join(ALGO_DIR, "config.yaml"))
    algo_info = cfg_dict.get("algorithm", {})
    mpc_params = cfg_dict.get("mpc", {})
    mpc_cfg = MPCConfig(**{k: v for k, v in mpc_params.items() if hasattr(MPCConfig, k)})

    display_name = algo_info.get("display_name", "02_mpc_baseline｜LIPM/SRBD+OSQP 滚动时域 QP-MPC 基线")
    short_diff = algo_info.get(
        "short_diff",
        "经典控制基线：零训练 50Hz SRBD+OSQP 滚动时域 QP-MPC + Capture Point 落足点 + MuJoCo 雅可比力矩映射",
    )

    print("=" * 78)
    print(f"[Stage 3 盲测] {display_name}")
    print(f"  核心改动 : {short_diff}")
    print(f"  评估 Run : {args.run_id} | 官方资产: Unitree G1 (43-DoF MJCF, 50Hz)")
    print(f"  评测协议 : {args.trials} Trials × {len(args.seeds)} Seeds {args.seeds}")
    print("=" * 78)

    run_seed_trials, aggregate_seeds = _load_baseline_eval_helpers()
    arena = UnitreeG1MuJoCoArena(sim_dt=0.0025, decimation=8, obs_mode="isaac_123")
    controller = G1QPMPCController(arena=arena, config=mpc_cfg)

    def mpc_policy(obs: np.ndarray) -> np.ndarray:
        if arena.step_count == 0:
            controller.reset()
        return controller.compute_action(obs)

    t_start = time.perf_counter()
    mpc_seed_res = []
    for s in args.seeds:
        r_mpc = run_seed_trials(arena, mpc_policy, seed=s, num_trials=args.trials)
        mpc_seed_res.append(r_mpc)
        print(
            f"  [Seed {s}] QP-MPC CFR={r_mpc['cfr_pct']:.1f}% | Surv={r_mpc['survival_sec']:.2f}s "
            f"| VelRMSE={r_mpc['vel_rmse']:.3f} | Height={r_mpc['final_pelvis_height']:.3f}m"
        )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    mpc_agg = aggregate_seeds(mpc_seed_res)
    solver_stats = controller.get_solver_stats()

    run_dir = os.path.join(ALGO_DIR, "runs", args.run_id)
    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)

    run_meta = {
        "algo_id": "02_mpc_baseline",
        "run_id": args.run_id,
        "task": "Unitree-G1-MuJoCo-QP-MPC",
        "display_name": f"{args.run_id}｜Unitree G1 SRBD+OSQP 滚动时域 QP-MPC",
        "short_diff": short_diff,
        "control_freq_hz": 50,
        "sim_dt": arena.sim_dt,
        "decimation": arena.decimation,
        "horizon": mpc_cfg.horizon,
        "dt_mpc": mpc_cfg.dt_mpc,
        "seeds": args.seeds,
        "trials_per_seed": args.trials,
        "status": "eval_passed",
        "elapsed_sec": elapsed_sec,
        "obs_dim": 123,
        "action_dim": 37,
        "solver_stats": solver_stats,
    }
    meta_path = os.path.join(run_dir, "run_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    proto_str = f"g1_mujoco_{args.trials}trials_{len(args.seeds)}seeds"
    summary = {
        "algo_id": "02_mpc_baseline",
        "run_id": args.run_id,
        "protocol": proto_str,
        "trials_per_seed": args.trials,
        "seeds": args.seeds,
        "cfr_pct": f"{mpc_agg['cfr_pct_mean']:.2f} ± {mpc_agg['cfr_pct_std']:.2f}",
        "survival_sec": f"{mpc_agg['survival_sec_mean']:.3f} ± {mpc_agg['survival_sec_std']:.3f}",
        "vel_rmse": f"{mpc_agg['vel_rmse_mean']:.3f} ± {mpc_agg['vel_rmse_std']:.3f}",
        "torque_smoothness": f"{mpc_agg['torque_smoothness_mean']:.2f} ± {mpc_agg['torque_smoothness_std']:.2f}",
        "final_pelvis_height": mpc_agg["final_pelvis_height_mean"],
        "mpc_qp_baseline": mpc_agg,
        "solver_stats": solver_stats,
    }
    out_json = os.path.join(eval_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 78)
    print(
        f"  ✓ QP-MPC 汇总 : CFR={summary['cfr_pct']}% | Surv={summary['survival_sec']}s "
        f"| VelRMSE={summary['vel_rmse']} | Height={summary['final_pelvis_height']}m"
    )
    print(
        f"  ✓ 求解器性能  : 均值 {solver_stats['mean_solve_ms']:.3f} ms/step "
        f"(P95={solver_stats['p95_solve_ms']:.3f} ms) | 回退次数={solver_stats['qp_fail_count']}/{solver_stats['total_steps']}"
    )
    print(f"  ✓ 元数据写入  : {meta_path}")
    print(f"  ✓ 盲测结果写入: {out_json}")


if __name__ == "__main__":
    main()