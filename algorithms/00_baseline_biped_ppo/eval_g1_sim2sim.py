"""
00_baseline_biped_ppo Stage 3：Unitree G1 官方 MuJoCo 100-Trials Sim-to-Sim 抗扰盲测
对比策略:
1. IsaacLab -> MuJoCo (g1_policy.onnx 零样本跨域迁移)
2. Pure-PD Baseline (保持默认参考关节角的纯关节 PD 控制基线)
遵循 AGENTS.md 规范：100 Trials 蒙特卡洛测试（摩擦/负载漂移 + 随机外部水平推力），跨 3 随机种子汇报 μ ± σ。
"""
import argparse
import json
import os
import sys
import numpy as np
import onnxruntime as ort

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.envs.g1_mujoco_arena import UnitreeG1MuJoCoArena  # noqa: E402


def run_seed_trials(
    arena: UnitreeG1MuJoCoArena,
    policy_fn,
    seed: int,
    num_trials: int = 100,
    horizon_steps: int = 200,  # 200 * 0.02s = 4.0s
) -> dict:
    rng = np.random.default_rng(seed)
    survived = 0
    survival_times = []
    vel_sq_errors = []
    torque_diffs = []
    final_heights = []

    for _ in range(num_trials):
        friction = float(rng.uniform(0.5, 1.25))
        payload = float(rng.uniform(-1.0, 2.0))
        cmd_vel = np.array(
            [rng.uniform(0.0, 0.8), rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)],
            dtype=np.float32,
        )
        push_step = int(rng.integers(30, 100))
        push_dur = 6  # 6 * 0.02s = 0.12s
        push_mag = float(rng.uniform(40.0, 120.0))
        push_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        push_force = np.array([push_mag * np.cos(push_angle), push_mag * np.sin(push_angle)], dtype=np.float32)

        obs = arena.reset(friction=friction, payload_mass_kg=payload, cmd_vel=cmd_vel)
        fallen = False
        steps_alive = 0
        trial_vel_err = []
        trial_tau_diff = []
        last_h = 0.78

        for step in range(horizon_steps):
            if step == push_step:
                arena.apply_external_push(push_force)
            elif step == push_step + push_dur:
                arena.clear_external_push()

            act = policy_fn(obs)
            info = arena.step(act)
            obs = info["obs"]
            last_h = float(info["pelvis_height"])

            vel_pred = np.array([info["lin_vel"][0], info["lin_vel"][1], info["ang_vel"][2]], dtype=np.float32)
            trial_vel_err.append(float(np.mean((vel_pred - cmd_vel) ** 2)))
            trial_tau_diff.append(float(info["torque_diff"]))
            steps_alive += 1
            if info["fallen"]:
                fallen = True
                break

        if not fallen:
            survived += 1
        survival_times.append(steps_alive * arena.control_dt)
        vel_sq_errors.append(float(np.sqrt(np.mean(trial_vel_err))))
        torque_diffs.append(float(np.mean(trial_tau_diff)))
        final_heights.append(last_h)

    return {
        "cfr_pct": 100.0 * survived / num_trials,
        "survival_sec": float(np.mean(survival_times)),
        "vel_rmse": float(np.mean(vel_sq_errors)),
        "torque_smoothness": float(np.mean(torque_diffs)),
        "final_pelvis_height": float(np.mean(final_heights)),
    }


def aggregate_seeds(seed_results: list) -> dict:
    keys = ["cfr_pct", "survival_sec", "vel_rmse", "torque_smoothness", "final_pelvis_height"]
    agg = {}
    for k in keys:
        vals = [r[k] for r in seed_results]
        agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)
    return agg


def main():
    parser = argparse.ArgumentParser(description="Unitree G1 MuJoCo 100-Trials Sim-to-Sim 抗扰盲测")
    parser.add_argument("--run_id", type=str, default="run_g1_rsl_01")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    run_dir = os.path.join(ALGO_DIR, "runs", args.run_id)
    onnx_path = os.path.join(run_dir, "checkpoints", "g1_policy.onnx")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"未找到导出策略: {onnx_path}，请先运行 Stage 2 训练")

    print("=" * 76)
    print(f"[Stage 3 盲测] 当前评估 Run: {args.run_id} | 官方资产: Unitree G1 (43-DoF MJCF)")
    print(f"               协议: {args.trials} Trials × {len(args.seeds)} Seeds {args.seeds}")
    print("=" * 76)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    arena = UnitreeG1MuJoCoArena()

    def onnx_policy(obs: np.ndarray) -> np.ndarray:
        return sess.run([out_name], {in_name: obs[None, :]})[0][0]

    def pure_pd_policy(_obs: np.ndarray) -> np.ndarray:
        return np.zeros(37, dtype=np.float32)

    onnx_seed_res = []
    pd_seed_res = []
    for s in args.seeds:
        r_onnx = run_seed_trials(arena, onnx_policy, seed=s, num_trials=args.trials)
        r_pd = run_seed_trials(arena, pure_pd_policy, seed=s, num_trials=args.trials)
        onnx_seed_res.append(r_onnx)
        pd_seed_res.append(r_pd)
        print(
            f"  [Seed {s}] ONNX CFR={r_onnx['cfr_pct']:.1f}% Surv={r_onnx['survival_sec']:.2f}s "
            f"| Pure-PD CFR={r_pd['cfr_pct']:.1f}% Surv={r_pd['survival_sec']:.2f}s"
        )

    onnx_agg = aggregate_seeds(onnx_seed_res)
    pd_agg = aggregate_seeds(pd_seed_res)

    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    summary = {
        "algo_id": "00_baseline_biped_ppo",
        "run_id": args.run_id,
        "protocol": f"g1_mujoco_{args.trials}trials_3seeds",
        "trials_per_seed": args.trials,
        "seeds": args.seeds,
        "cfr_pct": f"{onnx_agg['cfr_pct_mean']:.2f} ± {onnx_agg['cfr_pct_std']:.2f}",
        "survival_sec": f"{onnx_agg['survival_sec_mean']:.3f} ± {onnx_agg['survival_sec_std']:.3f}",
        "vel_rmse": f"{onnx_agg['vel_rmse_mean']:.3f} ± {onnx_agg['vel_rmse_std']:.3f}",
        "torque_smoothness": f"{onnx_agg['torque_smoothness_mean']:.2f} ± {onnx_agg['torque_smoothness_std']:.2f}",
        "final_pelvis_height": onnx_agg["final_pelvis_height_mean"],
        "isaac_to_mujoco_onnx": onnx_agg,
        "pure_pd_baseline": pd_agg,
    }
    out_json = os.path.join(eval_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 76)
    print(f"  ✓ IsaacLab->MuJoCo ONNX: CFR={summary['cfr_pct']}% | Surv={summary['survival_sec']}s | VelRMSE={summary['vel_rmse']}")
    print(f"  ✓ Pure-PD Baseline     : CFR={pd_agg['cfr_pct_mean']:.2f} ± {pd_agg['cfr_pct_std']:.2f}% | Surv={pd_agg['survival_sec_mean']:.3f} ± {pd_agg['survival_sec_std']:.3f}s")
    print(f"  ✓ 盲测结果已写入: {out_json}")


if __name__ == "__main__":
    main()
