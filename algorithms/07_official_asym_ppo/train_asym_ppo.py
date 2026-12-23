"""
07_official_asym_ppo 单阶段端到端非对称 PPO 训练与零特权 ONNX 导出主入口
Actor 仅接收 188D (47D × 4 帧历史) 零特权传感器；Critic 接收 215D (188D + 27D 特权信息)。
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="07_official_asym_ppo 官方端到端非对称 Actor-Critic PPO 训练")
parser.add_argument("--run_id", type=str, default="run_g1_asym_ppo_01", help="实验 Run ID")
parser.add_argument("--scene_mode", type=str, default="hardened", choices=["hardened", "flat"], help="hardened(对标06含延迟/PD/凹凸) 或 flat(对标05纯平地)")
parser.add_argument("--num_envs", type=int, default=512, help="并行环境数")
parser.add_argument("--max_iters", type=int, default=750, help="单阶段非对称 PPO 总训练轮数（默认 750 对齐 500T+250S）")
parser.add_argument("--seed", type=int, default=42, help="随机种子")
parser.add_argument("--no_resume", action="store_true", help="禁用断点续训")
parser.add_argument(
    "--diff",
    type=str,
    default="单阶段端到端非对称 PPO（Actor 188D 零特权 / Critic 215D 特权），免除两阶段蒸馏拟合损耗",
    help="相对基线的唯一核心改动（简体中文）",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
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
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
if ALGO_DIR not in sys.path:
    sys.path.insert(0, ALGO_DIR)

from env_cfg import (  # noqa: E402
    G1FlatAsymEnvCfg,
    G1HardenedAsymEnvCfg,
    G1OfficialAsymPPORunnerCfg,
    get_asym_ppo_env_cfg,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ENV_ID_MAP = {
    "hardened": ("Isaac-Velocity-AsymPPO-Hardened-UnitreeG1-12DoF-v0", G1HardenedAsymEnvCfg),
    "flat": ("Isaac-Velocity-AsymPPO-Flat-UnitreeG1-12DoF-v0", G1FlatAsymEnvCfg),
}
for _mode_key, (_env_id, _cfg_cls) in ENV_ID_MAP.items():
    if _env_id not in gym.envs.registry:
        gym.register(
            id=_env_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": _cfg_cls},
        )


class CsvAsymPPORunner(OnPolicyRunner):
    """自动记录单阶段非对称 PPO 训练指标到 metrics.csv，无缝对接 8090 大屏。"""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", csv_path=None):
        self._csv_path = csv_path
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        super().log(locs, width=width, pad=pad)
        if not self._csv_path:
            return
        os.makedirs(os.path.dirname(self._csv_path), exist_ok=True)
        write_header = not os.path.exists(self._csv_path)
        loss_dict = locs.get("loss_dict", {})
        rew_buf = locs.get("rewbuffer", [])
        len_buf = locs.get("lenbuffer", [])
        dt = max(1e-3, locs["collection_time"] + locs["learn_time"])
        main_loss = loss_dict.get("surrogate", 0.0)
        val_loss = loss_dict.get("value_function", 0.0)
        row = {
            "iter": int(locs["it"]),
            "mean_reward": f"{statistics.mean(rew_buf):.4f}" if len(rew_buf) > 0 else "0.0",
            "mean_ep_len": f"{statistics.mean(len_buf):.2f}" if len(len_buf) > 0 else "0.0",
            "primary_loss": f"{float(main_loss):.6f}",
            "value_loss": f"{float(val_loss):.6f}",
            "action_std": f"{float(self.alg.policy.action_std.mean().item()):.4f}",
            "learning_rate": f"{float(self.alg.learning_rate):.6f}",
            "fps": int((self.num_steps_per_env * self.env.num_envs) / dt),
        }
        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def _find_latest_ckpt(ckpt_dir: str) -> str | None:
    files = glob.glob(os.path.join(ckpt_dir, "model_*.pt"))
    if not files:
        return None
    files.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("_")[-1]))
    return files[-1]


def _verify_actor_onnx(policy_nn, normalizer, onnx_path: str, obs_dim: int, atol: float = 1e-5) -> float:
    """校验导出的零特权 Actor ONNX 与 PyTorch 推理数值一致性。"""
    actor_cpu = policy_nn.actor.cpu().eval()
    norm_cpu = normalizer.cpu().eval() if normalizer is not None else torch.nn.Identity()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    max_diff = 0.0
    for _ in range(4):
        dummy = torch.randn(1, obs_dim, dtype=torch.float32, device="cpu")
        with torch.no_grad():
            torch_out = actor_cpu(norm_cpu(dummy)).numpy()
        ort_out = sess.run([out_name], {in_name: dummy.numpy()})[0]
        max_diff = max(max_diff, float(np.max(np.abs(torch_out - ort_out))))
    if max_diff > atol:
        raise ValueError(f"Actor ONNX 校验误差超限: {max_diff:.2e} > {atol:.2e}")
    return max_diff


def main():
    run_dir = os.path.join(ALGO_DIR, "runs", args_cli.run_id)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    logs_dir = os.path.join(run_dir, "logs")
    eval_dir = os.path.join(run_dir, "eval")
    for d in (ckpt_dir, logs_dir, eval_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 78)
    print(f"[对比基准变化] 当前实验: 07_official_asym_ppo ({args_cli.run_id})")
    print(f"               场景模式={args_cli.scene_mode} | max_iters={args_cli.max_iters} | envs={args_cli.num_envs} | seed={args_cli.seed}")
    print(f"               相比基线唯一改动: {args_cli.diff}")
    print("=" * 78)

    device = args_cli.device if args_cli.device else "cuda:0"
    env_cfg = get_asym_ppo_env_cfg(args_cli.scene_mode)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = device
    env_cfg.seed = args_cli.seed
    env_cfg.log_dir = logs_dir

    env_id = ENV_ID_MAP[args_cli.scene_mode][0]
    t0 = time.time()
    env = gym.make(env_id, cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=None)

    metrics_csv = os.path.join(logs_dir, "metrics.csv")
    if args_cli.no_resume and os.path.exists(metrics_csv):
        os.remove(metrics_csv)

    runner_cfg = G1OfficialAsymPPORunnerCfg()
    runner_cfg.seed = args_cli.seed
    runner_cfg.device = device
    runner_cfg.max_iterations = args_cli.max_iters
    runner_cfg.save_interval = max(1, min(50, args_cli.max_iters))
    runner_cfg.run_name = args_cli.run_id

    dump_yaml(os.path.join(logs_dir, "env.yaml"), env_cfg)
    dump_yaml(os.path.join(logs_dir, "agent.yaml"), runner_cfg)

    runner = CsvAsymPPORunner(
        vec_env, runner_cfg.to_dict(), log_dir=ckpt_dir, device=device, csv_path=metrics_csv
    )
    if not args_cli.no_resume:
        prev_ckpt = _find_latest_ckpt(ckpt_dir)
        if prev_ckpt:
            print(f"[断点续训] 加载非对称 PPO 检查点: {prev_ckpt}")
            runner.load(prev_ckpt)

    print("[Phase 1/1] 开始单阶段端到端非对称 PPO 训练 (Actor 188D 零特权 / Critic 215D 特权)...")
    runner.learn(num_learning_iterations=args_cli.max_iters, init_at_random_ep_len=True)
    elapsed_sec = round(time.time() - t0, 2)

    policy_nn = runner.alg.policy
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=ckpt_dir, filename="g1_asym_ppo_actor.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=ckpt_dir, filename="g1_asym_ppo_actor.onnx")
    onnx_path = os.path.join(ckpt_dir, "g1_asym_ppo_actor.onnx")

    actor_obs_dim = int(policy_nn.actor[0].in_features)
    critic_obs_dim = int(policy_nn.critic[0].in_features)
    action_dim = int(policy_nn.actor[-1].out_features)
    max_diff = _verify_actor_onnx(policy_nn, normalizer, onnx_path, obs_dim=actor_obs_dim)

    meta = {
        "algo_id": "07_official_asym_ppo",
        "run_id": args_cli.run_id,
        "robot": "unitree_g1_12dof",
        "scene_mode": args_cli.scene_mode,
        "display_name": f"{args_cli.run_id}｜G1 官方端到端非对称 PPO ({args_cli.scene_mode})",
        "short_diff": args_cli.diff,
        "num_envs": args_cli.num_envs,
        "max_iters": args_cli.max_iters,
        "seed": args_cli.seed,
        "status": "train_onnx_passed",
        "elapsed_sec": elapsed_sec,
        "student_obs_dim": actor_obs_dim,
        "actor_obs_dim": actor_obs_dim,
        "critic_obs_dim": critic_obs_dim,
        "action_dim": action_dim,
        "action_scale": float(env_cfg.actions.joint_pos.scale),
        "gait_period": float(env_cfg.observations.policy.gait_phase.params.get("period", 0.6)),
        "onnx_path": onnx_path,
        "onnx_max_diff": max_diff,
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("=" * 78)
    print(f"[训练完成] 总耗时={elapsed_sec}s | Actor={actor_obs_dim}D | Critic={critic_obs_dim}D | Action={action_dim}D")
    print(f"           零特权 ONNX: {onnx_path} | max_abs_diff={max_diff:.2e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
