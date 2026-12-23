"""
00_baseline_biped_ppo Isaac Lab + RSL-RL 无头训练与 ONNX 导出主入口
默认采用 IsaacLab 内置 Unitree G1 (Isaac-Velocity-Flat-G1-v0) 跑通真实 GPU PhysX PPO 训练、
实时记录 metrics.csv 至 runs/<run_id>/logs/，并导出通过数值一致性校验的 ONNX 策略模型。
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys
import time

# 必须在导入 torch / isaaclab_tasks 前优先启动 AppLauncher
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="00_baseline_biped_ppo IsaacLab + RSL-RL 无头训练")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-G1-v0", help="IsaacLab 任务 ID")
parser.add_argument("--run_id", type=str, default="run_g1_rsl_01", help="实验 Run ID")
parser.add_argument("--num_envs", type=int, default=512, help="并行环境数（4070S 12GB 推荐 512~1024）")
parser.add_argument("--max_iterations", type=int, default=20, help="PPO 训练迭代轮数")
parser.add_argument("--seed", type=int, default=42, help="随机种子")
parser.add_argument("--no_resume", action="store_true", help="禁用自动断点续训")
parser.add_argument(
    "--diff",
    type=str,
    default="接入 IsaacLab 内置 Unitree G1 + RSL-RL 首条无头训练与 ONNX 导出",
    help="相对基线的唯一核心改动（简体中文）",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# 默认强制无头模式（适配 WSL2 GPU PhysX 并节约显存）
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class CsvLoggingOnPolicyRunner(OnPolicyRunner):
    """在标准 RSL-RL OnPolicyRunner 基础上同步写入工作区标准 metrics.csv。"""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", csv_path=None):
        self._csv_path = csv_path
        self._csv_initialized = False
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        super().log(locs, width=width, pad=pad)
        if not self._csv_path:
            return
        os.makedirs(os.path.dirname(self._csv_path), exist_ok=True)
        write_header = not self._csv_initialized and not os.path.exists(self._csv_path)
        loss_dict = locs.get("loss_dict", {})
        rew_buf = locs.get("rewbuffer", [])
        len_buf = locs.get("lenbuffer", [])
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        dt = max(1e-6, locs["collection_time"] + locs["learn_time"])
        row = {
            "iter": int(locs["it"]),
            "mean_reward": f"{statistics.mean(rew_buf):.4f}" if len(rew_buf) > 0 else "0.0",
            "mean_ep_len": f"{statistics.mean(len_buf):.2f}" if len(len_buf) > 0 else "0.0",
            "value_loss": f"{float(loss_dict.get('value_function', 0.0)):.6f}",
            "surrogate_loss": f"{float(loss_dict.get('surrogate', 0.0)):.6f}",
            "entropy_loss": f"{float(loss_dict.get('entropy', 0.0)):.6f}",
            "action_std": f"{float(self.alg.policy.action_std.mean().item()):.4f}",
            "learning_rate": f"{float(self.alg.learning_rate):.6f}",
            "fps": int(collection_size / dt),
        }
        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self._csv_initialized = True


def _find_latest_checkpoint(ckpt_dir: str) -> str | None:
    files = glob.glob(os.path.join(ckpt_dir, "model_*.pt"))
    if not files:
        return None

    def _step_key(path: str) -> int:
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            return int(stem.split("_")[-1])
        except ValueError:
            return -1

    files.sort(key=_step_key)
    return files[-1]


def _verify_onnx_parity(policy_nn, normalizer, onnx_path: str, obs_dim: int, atol: float = 1e-5) -> float:
    """对比 PyTorch 推理输出与 ONNXRuntime 推理输出的最大绝对误差（batch=1 连续采样验证）。"""
    actor_cpu = getattr(policy_nn, "actor", None) or getattr(policy_nn, "student")
    actor_cpu = actor_cpu.cpu().eval()
    norm_cpu = normalizer.cpu().eval() if normalizer is not None else torch.nn.Identity()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    batch_dim = sess.get_inputs()[0].shape[0]
    test_batch = batch_dim if isinstance(batch_dim, int) and batch_dim > 0 else 1

    max_diff = 0.0
    for _ in range(4):
        dummy = torch.randn(test_batch, obs_dim, dtype=torch.float32, device="cpu")
        with torch.no_grad():
            torch_out = actor_cpu(norm_cpu(dummy)).numpy()
        ort_out = sess.run([out_name], {in_name: dummy.numpy()})[0]
        max_diff = max(max_diff, float(np.max(np.abs(torch_out - ort_out))))
    if max_diff > atol:
        raise ValueError(f"ONNX 数值一致性校验失败: max_abs_diff={max_diff:.2e} > {atol:.2e}")
    return max_diff


def main():
    run_dir = os.path.join(ALGO_DIR, "runs", args_cli.run_id)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    logs_dir = os.path.join(run_dir, "logs")
    eval_dir = os.path.join(run_dir, "eval")
    for d in (ckpt_dir, logs_dir, eval_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 76)
    print(f"[对比基准变化] 当前实验: 00_baseline_biped_ppo ({args_cli.run_id})")
    print(f"               任务环境: {args_cli.task} | num_envs={args_cli.num_envs} | iters={args_cli.max_iterations}")
    print(f"               相比基线唯一改动: {args_cli.diff}")
    print("=" * 76)

    device = args_cli.device if args_cli.device else "cuda:0"
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=args_cli.num_envs)
    agent_cfg: RslRlBaseRunnerCfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    env_cfg.seed = args_cli.seed
    env_cfg.log_dir = logs_dir
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = device
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.save_interval = max(1, min(agent_cfg.save_interval, args_cli.max_iterations))
    agent_cfg.experiment_name = "00_baseline_biped_ppo"
    agent_cfg.run_name = args_cli.run_id

    meta_path = os.path.join(run_dir, "run_meta.json")
    meta = {
        "algo_id": "00_baseline_biped_ppo",
        "run_id": args_cli.run_id,
        "task": args_cli.task,
        "display_name": f"{args_cli.run_id}｜Unitree G1 RSL-RL 无头训练",
        "short_diff": args_cli.diff,
        "num_envs": args_cli.num_envs,
        "max_iterations": args_cli.max_iterations,
        "seed": args_cli.seed,
        "status": "running",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    dump_yaml(os.path.join(logs_dir, "env.yaml"), env_cfg)
    dump_yaml(os.path.join(logs_dir, "agent.yaml"), agent_cfg)

    t0 = time.time()
    env = gym.make(args_cli.task, cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    csv_path = os.path.join(logs_dir, "metrics.csv")
    if args_cli.no_resume and os.path.exists(csv_path):
        os.remove(csv_path)

    runner = CsvLoggingOnPolicyRunner(
        vec_env, agent_cfg.to_dict(), log_dir=ckpt_dir, device=agent_cfg.device, csv_path=csv_path
    )

    resumed_from = None
    if not args_cli.no_resume:
        latest_ckpt = _find_latest_checkpoint(ckpt_dir)
        if latest_ckpt:
            print(f"[断点续训] 加载已有检查点: {latest_ckpt}")
            runner.load(latest_ckpt)
            resumed_from = latest_ckpt

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    elapsed_sec = round(time.time() - t0, 2)

    # 提取策略网络与观测归一化器并导出 JIT + ONNX
    policy_nn = getattr(runner.alg, "policy", None) or runner.alg.actor_critic
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None) or getattr(
        policy_nn, "student_obs_normalizer", None
    )

    export_policy_as_jit(policy_nn, normalizer=normalizer, path=ckpt_dir, filename="g1_policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=ckpt_dir, filename="g1_policy.onnx")
    onnx_path = os.path.join(ckpt_dir, "g1_policy.onnx")

    actor_mod = getattr(policy_nn, "actor", None) or getattr(policy_nn, "student")
    obs_dim = int(actor_mod[0].in_features)
    action_dim = int(actor_mod[-1].out_features)
    max_diff = _verify_onnx_parity(policy_nn, normalizer, onnx_path, obs_dim=obs_dim)

    meta.update(
        {
            "status": "train_onnx_passed",
            "elapsed_sec": elapsed_sec,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "onnx_path": onnx_path,
            "onnx_max_diff": max_diff,
            "resumed_from": resumed_from,
        }
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("=" * 76)
    print(f"[Stage 2 完成] 耗时={elapsed_sec}s | obs_dim={obs_dim} | action_dim={action_dim}")
    print(f"               ONNX 导出路径: {onnx_path}")
    print(f"               ONNX 数值一致误差 max_abs_diff={max_diff:.2e} (< 1e-5)")
    print("=" * 76)


if __name__ == "__main__":
    main()
    # WSL2 下保存完所有文件后直接退出，避开 simulation_app.close() 在缺少原生 Vulkan ICD 时的析构挂起
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
