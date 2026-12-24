"""
10_parkour_sym_v2 对称版直桥楼梯端到端非对称 PPO 训练与 ONNX 导出主入口。
集成：rsl_rl 原生 symmetry_cfg（2× 左右镜像数据增强 + Mirror Loss coeff=1.0）。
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

parser = argparse.ArgumentParser(description="10_parkour_sym_v2 对称版直桥楼梯 v2 训练")
parser.add_argument("--run_id", type=str, default="run_parkour_sym_v2_1500", help="实验 Run ID")
parser.add_argument("--task", type=str, default="v2", choices=["v2", "polish_v21"], help="v2(基础对称直桥) / polish_v21(纯直桥高阶+1m短起步)")
parser.add_argument("--num_envs", type=int, default=512, help="并行环境数")
parser.add_argument("--max_iters", type=int, default=1500, help="总训练轮数")
parser.add_argument("--mirror_coeff", type=float, default=1.0, help="左右镜像损失权重")
parser.add_argument("--lr", type=float, default=1.0e-3, help="初始学习率")
parser.add_argument("--init_ckpt", type=str, default=None, help="精修热启动权重路径（保留优化器动量防 R10 飞踹）")
parser.add_argument("--seed", type=int, default=42, help="随机种子")
parser.add_argument("--no_resume", action="store_true", help="禁用断点续训")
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

from env_cfg import G1ParkourSymV2EnvCfg, G1ParkourSymV21PolishEnvCfg, G1ParkourSymV2PPORunnerCfg  # noqa: E402
from symmetry_g1 import data_augmentation_func_g1_parkour  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ENV_ID_MAP = {
    "v2": ("Isaac-Velocity-ParkourSymV2-UnitreeG1-12DoF-v0", G1ParkourSymV2EnvCfg),
    "polish_v21": ("Isaac-Velocity-ParkourSymV21Polish-UnitreeG1-12DoF-v0", G1ParkourSymV21PolishEnvCfg),
}
for _tk, (_eid, _ecfg) in ENV_ID_MAP.items():
    if _eid not in gym.envs.registry:
        gym.register(
            id=_eid,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": _ecfg},
        )


def _write_csv_row(csv_path: str, locs: dict, num_steps: int, num_envs: int, action_std_val: float, lr: float):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path)
    loss_dict = locs.get("loss_dict", {})
    rew_buf = locs.get("rewbuffer", [])
    len_buf = locs.get("lenbuffer", [])
    dt = max(1e-3, locs["collection_time"] + locs["learn_time"])
    ep_infos = locs.get("ep_infos", [])
    terr_lvl = 0.0
    if ep_infos:
        vals = [float(info["Curriculum/terrain_levels"]) for info in ep_infos if "Curriculum/terrain_levels" in info]
        if vals:
            terr_lvl = statistics.mean(vals)
    row = {
        "iter": int(locs["it"]),
        "mean_reward": f"{statistics.mean(rew_buf):.4f}" if len(rew_buf) > 0 else "0.0",
        "mean_ep_len": f"{statistics.mean(len_buf):.2f}" if len(len_buf) > 0 else "0.0",
        "primary_loss": f"{float(loss_dict.get('surrogate', 0.0)):.6f}",
        "value_loss": f"{float(loss_dict.get('value_function', 0.0)):.6f}",
        "symmetry_loss": f"{float(loss_dict.get('symmetry', 0.0)):.6f}",
        "action_std": f"{float(action_std_val):.4f}",
        "learning_rate": f"{float(lr):.6f}",
        "fps": int((num_steps * num_envs) / dt),
        "terrain_level": f"{terr_lvl:.3f}",
    }
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class CsvSymOnPolicyRunner(OnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", csv_path=None):
        self._csv_path = csv_path
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        super().log(locs, width=width, pad=pad)
        if self._csv_path:
            _write_csv_row(
                self._csv_path,
                locs,
                self.num_steps_per_env,
                self.env.num_envs,
                self.alg.policy.action_std.mean().item(),
                self.alg.learning_rate,
            )


def _find_latest_ckpt(ckpt_dir: str) -> str | None:
    files = glob.glob(os.path.join(ckpt_dir, "model_*.pt"))
    if not files:
        return None
    files.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("_")[-1]))
    return files[-1]


def _verify_onnx(net_mod, normalizer, onnx_path: str, obs_dim: int, atol: float = 1e-5) -> float:
    mod_cpu = net_mod.cpu().eval()
    norm_cpu = normalizer.cpu().eval() if normalizer is not None else torch.nn.Identity()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    max_diff = 0.0
    for _ in range(4):
        dummy = torch.randn(1, obs_dim, dtype=torch.float32, device="cpu")
        with torch.no_grad():
            torch_out = mod_cpu(norm_cpu(dummy)).numpy()
        ort_out = sess.run([out_name], {in_name: dummy.numpy()})[0]
        max_diff = max(max_diff, float(np.max(np.abs(torch_out - ort_out))))
    if max_diff > atol:
        raise ValueError(f"ONNX 校验误差超限: {max_diff:.2e} > {atol:.2e}")
    return max_diff


def main():
    run_dir = os.path.join(ALGO_DIR, "runs", args_cli.run_id)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    logs_dir = os.path.join(run_dir, "logs")
    eval_dir = os.path.join(run_dir, "eval")
    for d in (ckpt_dir, logs_dir, eval_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 84)
    print(f"[10_parkour_sym_v2] Run={args_cli.run_id} | Task={args_cli.task} | Envs={args_cli.num_envs} | Iters={args_cli.max_iters} | MirrorCoeff={args_cli.mirror_coeff} | LR={args_cli.lr}")
    print("核心改动: 左右镜像增强+Mirror Loss | 直桥悬崖楼梯 | wz∈[-0.8,+0.8] | 强偏航追踪")
    print("=" * 84)

    device = args_cli.device if args_cli.device else "cuda:0"
    env_id, env_cfg_cls = ENV_ID_MAP[args_cli.task]
    env_cfg = env_cfg_cls()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = device
    env_cfg.seed = args_cli.seed
    env_cfg.log_dir = logs_dir

    t0 = time.time()
    env = gym.make(env_id, cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=None)
    dump_yaml(os.path.join(logs_dir, "env.yaml"), env_cfg)

    metrics_csv = os.path.join(logs_dir, "metrics.csv")
    if args_cli.no_resume and os.path.exists(metrics_csv):
        os.remove(metrics_csv)

    runner_cfg = G1ParkourSymV2PPORunnerCfg()
    runner_cfg.seed = args_cli.seed
    runner_cfg.device = device
    runner_cfg.max_iterations = args_cli.max_iters
    runner_cfg.save_interval = max(1, min(50, args_cli.max_iters))
    runner_cfg.run_name = args_cli.run_id
    runner_cfg.algorithm.learning_rate = float(args_cli.lr)
    dump_yaml(os.path.join(logs_dir, "agent.yaml"), runner_cfg)

    train_dict = runner_cfg.to_dict()
    train_dict["algorithm"]["symmetry_cfg"] = {
        "use_data_augmentation": True,
        "use_mirror_loss": True,
        "mirror_loss_coeff": float(args_cli.mirror_coeff),
        "data_augmentation_func": data_augmentation_func_g1_parkour,
    }

    runner = CsvSymOnPolicyRunner(vec_env, train_dict, log_dir=ckpt_dir, device=device, csv_path=metrics_csv)
    prev = None if args_cli.no_resume else _find_latest_ckpt(ckpt_dir)
    if prev:
        runner.load(prev)
    elif args_cli.init_ckpt:
        print(f"[热启动精修] 保留优化器动量加载: {args_cli.init_ckpt}")
        runner.load(args_cli.init_ckpt, load_optimizer=True)
        runner.current_learning_iteration = 0
        # 精修阶段手动重置当前 lr（load_optimizer 会带回旧 lr）
        runner.alg.learning_rate = float(args_cli.lr)
        for pg in runner.alg.optimizer.param_groups:
            pg["lr"] = float(args_cli.lr)
    runner.learn(num_learning_iterations=args_cli.max_iters, init_at_random_ep_len=True)
    elapsed_sec = round(time.time() - t0, 2)

    policy_nn = runner.alg.policy
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
    onnx_name = "g1_parkour_sym_v2.onnx"
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=ckpt_dir, filename="g1_parkour_sym_v2.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=ckpt_dir, filename=onnx_name)
    onnx_path = os.path.join(ckpt_dir, onnx_name)
    deploy_dim = int(policy_nn.actor[0].in_features)
    priv_dim = int(policy_nn.critic[0].in_features)
    max_diff = _verify_onnx(policy_nn.actor, normalizer, onnx_path, obs_dim=deploy_dim)

    meta = {
        "algo_id": "10_parkour_sym_v2",
        "run_id": args_cli.run_id,
        "task": args_cli.task,
        "init_ckpt": args_cli.init_ckpt,
        "robot": "unitree_g1_12dof",
        "display_name": f"{args_cli.run_id}｜G1 对称版直桥楼梯 ({args_cli.task})",
        "short_diff": (
            f"v2.1 精修 (mirror={args_cli.mirror_coeff}, lr={args_cli.lr}) | 100% 纯直桥高阶 0.08~0.14m | 短起步距 1.0m | 保留优化器动量"
            if args_cli.task == "polish_v21"
            else "左右镜像增强+Mirror Loss(1.0) | 直桥悬崖上下楼梯 | wz∈[-0.8,+0.8] | 强偏航追踪(exp std=0.15 w=3.5 + L2=-0.50)"
        ),
        "d435i_offset_x": 0.55,
        "num_envs": args_cli.num_envs,
        "mirror_coeff": args_cli.mirror_coeff,
        "seed": args_cli.seed,
        "status": "train_onnx_passed",
        "elapsed_sec": elapsed_sec,
        "student_obs_dim": deploy_dim,
        "priv_obs_dim": priv_dim,
        "action_dim": 12,
        "action_scale": 0.25,
        "gait_period": 0.6,
        "onnx_path": onnx_path,
        "onnx_max_diff": max_diff,
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[完成] {args_cli.run_id} 训练完成 | 耗时={elapsed_sec}s | ONNX={onnx_path} (diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
