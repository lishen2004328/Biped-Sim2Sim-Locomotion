"""
00_baseline_biped_ppo Stage 1 极速冒烟与 Sim-to-Sim 最小闭环测试
验证内容:
1. 非对称 Teacher-Student 网络前向与反向传播（无 NaN，CUDA 耗时验证）
2. 确定性 Student Actor 导出 ONNX 并校验数值一致性 (<1e-5)
3. 将 ONNX 策略直接加载进 MuJoCo 双足基准考场完成 100 步物理推演与瞬时推力注入
4. 自动向 runs/run_smoke/ 写入真实运行遥测，供 8089 监控大屏即时读取
"""
import csv
import json
import os
import sys
import time
import numpy as np
import torch

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
for p in (ALGO_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from policy import BipedBaselinePolicy  # noqa: E402
from src.core.onnx_exporter import export_and_verify_onnx  # noqa: E402
from src.envs.mujoco_eval_arena import MuJoCoBipedArena  # noqa: E402


def main():
    print("=" * 72)
    print("[对比基准变化] 当前实验: 00_baseline_biped_ppo (run_smoke)")
    print("               相比基线唯一改动: 初始黄金基线 (非对称 Teacher-Student)")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1] 计算设备: {device}")

    batch_size = 8
    policy = BipedBaselinePolicy(student_obs_dim=47, teacher_obs_dim=70, action_dim=12).to(device)
    s_obs = torch.randn(batch_size, 47, device=device)
    t_obs = torch.randn(batch_size, 70, device=device)

    t0 = time.time()
    actions, values = policy(s_obs, t_obs)
    loss = (actions ** 2).mean() + (values ** 2).mean()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    fb_ms = (time.time() - t0) * 1000.0

    assert not torch.isnan(actions).any() and not torch.isnan(values).any()
    assert actions.shape == (batch_size, 12) and values.shape == (batch_size, 1)
    print(f"  ✓ 前向+反向传播通过 | action={tuple(actions.shape)} value={tuple(values.shape)} | {fb_ms:.2f} ms")

    run_dir = os.path.join(ALGO_DIR, "runs", "run_smoke")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    logs_dir = os.path.join(run_dir, "logs")
    eval_dir = os.path.join(run_dir, "eval")
    for d in (ckpt_dir, logs_dir, eval_dir):
        os.makedirs(d, exist_ok=True)

    onnx_path = os.path.join(ckpt_dir, "student_actor_smoke.onnx")
    max_diff = export_and_verify_onnx(policy, obs_dim=47, export_path=onnx_path)
    print(f"  ✓ ONNX 导出与一致性校验通过 | max_abs_diff={max_diff:.2e} | {onnx_path}")

    # 使用 ONNXRuntime 在 MuJoCo 双足考场中跑 100 步含推力最小闭环
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    arena = MuJoCoBipedArena()
    obs = arena.reset(friction=0.9)
    heights = []
    for step_idx in range(100):
        if step_idx == 40:
            arena.apply_external_push(np.array([12.0, -5.0]))
        elif step_idx == 45:
            arena.clear_external_push()
        act = sess.run(["action"], {"obs": obs[None, :]})[0][0]
        info = arena.step(act)
        obs = info["obs"]
        heights.append(info["pelvis_height"])

    print(
        f"  ✓ MuJoCo Sim-to-Sim 100步推演通过 | 初始骨盆高={heights[0]:.3f}m -> 末步高={heights[-1]:.3f}m"
    )

    # 写入运行元信息与基础日志，打通 8089 大屏链路
    meta = {
        "algo_id": "00_baseline_biped_ppo",
        "run_id": "run_smoke",
        "display_name": "run_smoke｜Stage 1 冒烟与 MuJoCo 跨域连通自检",
        "short_diff": "基线首次 ONNX -> MuJoCo 链路连通性自检",
        "status": "smoke_passed",
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(os.path.join(logs_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "pelvis_height", "loss"])
        for i, h in enumerate(heights):
            writer.writerow([i + 1, f"{h:.4f}", f"{float(loss.item()):.6f}"])

    eval_summary = {
        "algo_id": "00_baseline_biped_ppo",
        "run_id": "run_smoke",
        "protocol": "smoke_100_steps_mujoco",
        "onnx_max_diff": max_diff,
        "forward_backward_ms": round(fb_ms, 2),
        "final_pelvis_height": round(heights[-1], 4),
        "note": "Stage 1 冒烟链路验收结果，正式 100 Trials 盲测请运行 run_eval.sh",
    }
    with open(os.path.join(eval_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, ensure_ascii=False, indent=2)

    print("[Stage 1] 00_baseline_biped_ppo 最小闭环验证圆满通过！")


if __name__ == "__main__":
    main()
