"""
05_g1_12dof_aligned_distill Stage 3：Unitree G1 同源 12-DoF 零特权 ONNX 100-Trials Sim-to-Sim 盲测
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

from src.envs.g1_12dof_mujoco_arena import UnitreeG112DoFMuJoCoArena  # noqa: E402


def run_seed_trials(arena: UnitreeG112DoFMuJoCoArena, policy_fn, seed: int, num_trials: int = 100, horizon_steps: int = 200) -> dict:
    rng = np.random.default_rng(seed)
    survived = 0
    survival_times, vel_sq_errors, torque_diffs, final_heights = [], [], [], []

    for _ in range(num_trials):
        friction = float(rng.uniform(0.5, 1.25))
        payload = float(rng.uniform(-1.0, 2.0))
        cmd_vel = np.array(
            [rng.uniform(0.0, 0.8), rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)],
            dtype=np.float32,
        )
        push_step = int(rng.integers(30, 100))
        push_dur = 6
        push_mag = float(rng.uniform(40.0, 120.0))
        push_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        push_force = np.array([push_mag * np.cos(push_angle), push_mag * np.sin(push_angle)], dtype=np.float32)

        obs = arena.reset(friction=friction, payload_mass_kg=payload, cmd_vel=cmd_vel)
        fallen = False
        steps_alive = 0
        trial_vel_err, trial_tau_diff = [], []
        last_h = 0.785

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
    parser = argparse.ArgumentParser(description="05_g1_12dof_aligned_distill G1 同源 12-DoF 100-Trials 盲测")
    parser.add_argument("--run_id", type=str, default="run_g1_12dof_01")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    run_dir = os.path.join(ALGO_DIR, "runs", args.run_id)
    onnx_path = os.path.join(run_dir, "checkpoints", "g1_12dof_student_policy.onnx")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"未找到 Student ONNX: {onnx_path}")

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_dim = int(in_meta.shape[1]) if len(in_meta.shape) > 1 and isinstance(in_meta.shape[1], int) else 47
    out_name = sess.get_outputs()[0].name
    obs_mode = "student_47_hist4" if in_dim == 188 else "student"

    print("=" * 78)
    print(f"[Stage 3 盲测] 05_g1_12dof_aligned_distill ({args.run_id}) | Unitree G1 12-DoF ({obs_mode})")
    print(f"               协议: {args.trials} Trials × {len(args.seeds)} Seeds {args.seeds}")
    print("=" * 78)

    meta_path = os.path.join(run_dir, "run_meta.json")
    gait_period = 0.8
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            gait_period = float(json.load(mf).get("gait_period", 0.8))

    arena = UnitreeG112DoFMuJoCoArena(obs_mode=obs_mode, gait_period=gait_period)

    def student_policy(obs: np.ndarray) -> np.ndarray:
        return sess.run([out_name], {in_name: obs[None, :]})[0][0]

    def pure_pd_policy(_obs: np.ndarray) -> np.ndarray:
        return np.zeros(arena.num_actions, dtype=np.float32)

    onnx_seed_res, pd_seed_res = [], []
    for s in args.seeds:
        r_onnx = run_seed_trials(arena, student_policy, seed=s, num_trials=args.trials)
        r_pd = run_seed_trials(arena, pure_pd_policy, seed=s, num_trials=args.trials)
        onnx_seed_res.append(r_onnx)
        pd_seed_res.append(r_pd)
        print(
            f"  [Seed {s}] Student ONNX CFR={r_onnx['cfr_pct']:.1f}% Surv={r_onnx['survival_sec']:.2f}s "
            f"| Pure-PD CFR={r_pd['cfr_pct']:.1f}% Surv={r_pd['survival_sec']:.2f}s"
        )

    onnx_agg = aggregate_seeds(onnx_seed_res)
    pd_agg = aggregate_seeds(pd_seed_res)
    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    summary = {
        "algo_id": "05_g1_12dof_aligned_distill",
        "run_id": args.run_id,
        "robot": "unitree_g1_12dof",
        "protocol": f"g1_12dof_student47_{args.trials}trials_{len(args.seeds)}seeds",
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
    out_json = os.path.join(eval_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 78)
    print(
        f"  ✓ 05_g1_12dof_aligned_distill: CFR={summary['cfr_pct']}% | Surv={summary['survival_sec']}s "
        f"| VelRMSE={summary['vel_rmse']} | Smooth={summary['torque_smoothness']}"
    )
    print(f"  ✓ 盲测结果已写入: {out_json}")


if __name__ == "__main__":
    main()
