"""
04_booster_t1_distill Stage 3：Booster T1 零特权 Student ONNX MuJoCo 100-Trials Sim-to-Sim 抗扰盲测
物理考场：src/envs/t1_mujoco_arena.py (基于 BoosterRobotics/booster_gym 官方 T1_locomotion.xml)
评测协议：100 Trials 蒙特卡洛随机化（摩擦/负载漂移 + 随机外部水平推力），跨 3 随机种子 [42, 43, 44] 汇报 μ ± σ。
严格约束：策略仅接收 47 维零特权真实传感器观测 (obs_mode="student")。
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

from src.envs.t1_mujoco_arena import BoosterT1MuJoCoArena  # noqa: E402


def run_seed_trials(
    arena: BoosterT1MuJoCoArena,
    policy_fn,
    seed: int,
    num_trials: int = 100,
    horizon_steps: int = 200,  # 200 * 0.02s = 4.0s
) -> dict:
    """在指定随机种子下运行 num_trials 次 MuJoCo 跨域抗扰盲测。"""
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
        last_h = 0.70

        for step in range(horizon_steps):
            if step == push_step:
                arena.apply_external_push(push_force)
            elif step == push_step + push_dur:
                arena.clear_external_push()

            act = policy_fn(obs)
            info = arena.step(act)
            obs = info["obs"]
            last_h = float(info["trunk_height"])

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
    """跨随机种子汇总均值与标准差。"""
    keys = ["cfr_pct", "survival_sec", "vel_rmse", "torque_smoothness", "final_pelvis_height"]
    agg = {}
    for k in keys:
        vals = [r[k] for r in seed_results]
        agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)
    return agg


def main():
    parser = argparse.ArgumentParser(description="04_booster_t1_distill Booster T1 100-Trials 盲测")
    parser.add_argument("--run_id", type=str, default="run_t1_distill_01", help="实验 Run ID")
    parser.add_argument("--trials", type=int, default=100, help="每个种子的蒙特卡洛测试次数")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="随机种子列表")
    parser.add_argument("--pure_pd_only", action="store_true", help="仅运行 Pure-PD 基线（用于训练前考场基准检验）")
    args = parser.parse_args()

    run_dir = os.path.join(ALGO_DIR, "runs", args.run_id)
    onnx_path = os.path.join(run_dir, "checkpoints", "t1_student_policy.onnx")
    if not args.pure_pd_only and not os.path.exists(onnx_path):
        raise FileNotFoundError(f"未找到 Student ONNX: {onnx_path}，请先运行 Stage 2 训练或添加 --pure_pd_only")

    meta_path = os.path.join(run_dir, "run_meta.json")
    action_scale = 0.5
    gait_period = 0.8
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta_obj = json.load(mf)
            action_scale = float(meta_obj.get("action_scale", 0.5))
            gait_period = float(meta_obj.get("gait_period", 0.8))

    obs_mode = "student"
    if not args.pure_pd_only:
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_meta = sess.get_inputs()[0]
        in_name = in_meta.name
        in_dim = int(in_meta.shape[1]) if len(in_meta.shape) > 1 and isinstance(in_meta.shape[1], int) else 47
        out_name = sess.get_outputs()[0].name
        obs_mode = "student_47_hist4" if in_dim == 188 else "student"

    print("=" * 78)
    print(f"[Stage 3 盲测] 04_booster_t1_distill ({args.run_id}) | Booster T1 12-DoF ({obs_mode}, scale={action_scale})")
    print(f"               协议: {args.trials} Trials × {len(args.seeds)} Seeds {args.seeds}")
    print("=" * 78)

    arena = BoosterT1MuJoCoArena(obs_mode=obs_mode, gait_period=gait_period, action_scale=action_scale)

    def pure_pd_policy(_obs: np.ndarray) -> np.ndarray:
        return np.zeros(arena.num_actions, dtype=np.float32)

    pd_seed_res = []
    onnx_seed_res = []
    if not args.pure_pd_only:
        def student_policy(obs: np.ndarray) -> np.ndarray:
            return sess.run([out_name], {in_name: obs[None, :]})[0][0]

        for s in args.seeds:
            r_onnx = run_seed_trials(arena, student_policy, seed=s, num_trials=args.trials)
            r_pd = run_seed_trials(arena, pure_pd_policy, seed=s, num_trials=args.trials)
            onnx_seed_res.append(r_onnx)
            pd_seed_res.append(r_pd)
            print(
                f"  [Seed {s}] Student ONNX CFR={r_onnx['cfr_pct']:.1f}% Surv={r_onnx['survival_sec']:.2f}s "
                f"| Pure-PD CFR={r_pd['cfr_pct']:.1f}% Surv={r_pd['survival_sec']:.2f}s"
            )
    else:
        for s in args.seeds:
            r_pd = run_seed_trials(arena, pure_pd_policy, seed=s, num_trials=args.trials)
            pd_seed_res.append(r_pd)
            print(
                f"  [Seed {s}] Pure-PD Baseline CFR={r_pd['cfr_pct']:.1f}% | Surv={r_pd['survival_sec']:.2f}s "
                f"| VelRMSE={r_pd['vel_rmse']:.3f} | Smooth={r_pd['torque_smoothness']:.2f}"
            )

    pd_agg = aggregate_seeds(pd_seed_res)
    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)

    if onnx_seed_res:
        onnx_agg = aggregate_seeds(onnx_seed_res)
        summary = {
            "algo_id": "04_booster_t1_distill",
            "run_id": args.run_id,
            "robot": "booster_t1_12dof",
            "protocol": f"t1_student47_{args.trials}trials_{len(args.seeds)}seeds",
            "trials_per_seed": args.trials,
            "seeds": args.seeds,
            "cfr_pct": f"{onnx_agg['cfr_pct_mean']:.2f} ± {onnx_agg['cfr_pct_std']:.2f}",
            "survival_sec": f"{onnx_agg['survival_sec_mean']:.3f} ± {onnx_agg['survival_sec_std']:.3f}",
            "vel_rmse": f"{onnx_agg['vel_rmse_mean']:.3f} ± {onnx_agg['vel_rmse_std']:.3f}",
            "torque_smoothness": f"{onnx_agg['torque_smoothness_mean']:.2f} ± {onnx_agg['torque_smoothness_std']:.2f}",
            "final_pelvis_height": onnx_agg["final_pelvis_height_mean"],
            "student_distill_onnx": onnx_agg,
            "pure_pd_baseline": pd_agg,
        }
    else:
        summary = {
            "algo_id": "04_booster_t1_distill",
            "run_id": args.run_id,
            "robot": "booster_t1_12dof",
            "protocol": f"t1_pure_pd_{args.trials}trials_{len(args.seeds)}seeds",
            "trials_per_seed": args.trials,
            "seeds": args.seeds,
            "cfr_pct": f"{pd_agg['cfr_pct_mean']:.2f} ± {pd_agg['cfr_pct_std']:.2f}",
            "survival_sec": f"{pd_agg['survival_sec_mean']:.3f} ± {pd_agg['survival_sec_std']:.3f}",
            "vel_rmse": f"{pd_agg['vel_rmse_mean']:.3f} ± {pd_agg['vel_rmse_std']:.3f}",
            "torque_smoothness": f"{pd_agg['torque_smoothness_mean']:.2f} ± {pd_agg['torque_smoothness_std']:.2f}",
            "final_pelvis_height": pd_agg["final_pelvis_height_mean"],
            "pure_pd_baseline": pd_agg,
        }

    out_json = os.path.join(eval_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 78)
    print(
        f"  ✓ 04_booster_t1_distill: CFR={summary['cfr_pct']}% | Surv={summary['survival_sec']}s "
        f"| VelRMSE={summary['vel_rmse']} | Smooth={summary['torque_smoothness']}"
    )
    print(f"  ✓ 盲测结果已写入: {out_json}")


if __name__ == "__main__":
    main()