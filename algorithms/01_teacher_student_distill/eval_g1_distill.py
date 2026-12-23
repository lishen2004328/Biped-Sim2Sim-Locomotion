"""
01_teacher_student_distill Stage 3：零特权 Student ONNX 的 MuJoCo 100-Trials Sim-to-Sim 抗扰盲测
与 00_baseline_biped_ppo 完全共享同一个物理考场、推力分布与种子 [42, 43, 44]，
唯一不同之处在于严格使用 122 维零特权真实传感器观测 (obs_mode="student_122")。
"""
import argparse
import json
import os
import sys
import numpy as np
import onnxruntime as ort

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
BASELINE_DIR = os.path.join(ROOT_DIR, "algorithms", "00_baseline_biped_ppo")
for p in (ROOT_DIR, BASELINE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_g1_sim2sim import aggregate_seeds, run_seed_trials  # noqa: E402
from src.envs.g1_mujoco_arena import UnitreeG1MuJoCoArena  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="01_teacher_student_distill G1 100-Trials 盲测")
    parser.add_argument("--run_id", type=str, default="run_g1_distill_01")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    run_dir = os.path.join(ALGO_DIR, "runs", args.run_id)
    onnx_path = os.path.join(run_dir, "checkpoints", "g1_student_policy.onnx")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"未找到 Student ONNX: {onnx_path}")

    print("=" * 78)
    print(f"[Stage 3 盲测] 01_teacher_student_distill ({args.run_id}) | Student 122-DoF 零特权观测")
    print(f"               协议: {args.trials} Trials × {len(args.seeds)} Seeds {args.seeds}")
    print("=" * 78)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_dim = int(in_meta.shape[1]) if len(in_meta.shape) > 1 and isinstance(in_meta.shape[1], int) else 122
    out_name = sess.get_outputs()[0].name
    obs_mode = "student_122_hist4" if in_dim == 488 else "student_122"
    print(f"  [自动对齐] 检测到 ONNX 输入维度={in_dim}，切换 MuJoCo 观测模式 obs_mode='{obs_mode}'")
    arena = UnitreeG1MuJoCoArena(obs_mode=obs_mode, gait_period=0.8)

    def student_policy(obs: np.ndarray) -> np.ndarray:
        return sess.run([out_name], {in_name: obs[None, :]})[0][0]

    seed_res = []
    for s in args.seeds:
        r = run_seed_trials(arena, student_policy, seed=s, num_trials=args.trials)
        seed_res.append(r)
        print(
            f"  [Seed {s}] Student ONNX CFR={r['cfr_pct']:.1f}% | Surv={r['survival_sec']:.2f}s "
            f"| VelRMSE={r['vel_rmse']:.3f} | Smooth={r['torque_smoothness']:.2f}"
        )

    agg = aggregate_seeds(seed_res)
    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    proto_tag = "g1_student488_hist4" if obs_mode == "student_122_hist4" else "g1_student122"
    summary = {
        "algo_id": "01_teacher_student_distill",
        "run_id": args.run_id,
        "protocol": f"{proto_tag}_{args.trials}trials_{len(args.seeds)}seeds",
        "trials_per_seed": args.trials,
        "seeds": args.seeds,
        "cfr_pct": f"{agg['cfr_pct_mean']:.2f} ± {agg['cfr_pct_std']:.2f}",
        "survival_sec": f"{agg['survival_sec_mean']:.3f} ± {agg['survival_sec_std']:.3f}",
        "vel_rmse": f"{agg['vel_rmse_mean']:.3f} ± {agg['vel_rmse_std']:.3f}",
        "torque_smoothness": f"{agg['torque_smoothness_mean']:.2f} ± {agg['torque_smoothness_std']:.2f}",
        "final_pelvis_height": agg["final_pelvis_height_mean"],
        "student_distill_onnx": agg,
    }
    out_json = os.path.join(eval_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 78)
    print(
        f"  ✓ 01_teacher_student_distill: CFR={summary['cfr_pct']}% | Surv={summary['survival_sec']}s "
        f"| VelRMSE={summary['vel_rmse']} | Smooth={summary['torque_smoothness']}"
    )
    print(f"  ✓ 盲测结果已写入: {out_json}")


if __name__ == "__main__":
    main()
