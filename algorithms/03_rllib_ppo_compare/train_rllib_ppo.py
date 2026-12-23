"""
03_rllib_ppo_compare：Ray RLlib CPU-Worker PPO 训练与吞吐对比脚本
功能：
1. 在标准 Gymnasium 封装 (MujocoBipedGymEnv, student_122) 上执行 Ray RLlib PPO 训练；
2. 支持 --smoke 快速冒烟验证与完整 CPU 多进程吞吐/收敛基准测试；
3. 实时将训练曲线与 FPS 写入 runs/<run_id>/logs/metrics.csv 与 run_meta.json；
4. 若尚未安装 ray[rllib]，优雅降级输出中文安全安装引导（绝不自动运行 pip install）。
"""
import argparse
import csv
import inspect
import json
import os
import sys
import time
from typing import Any, Dict, Optional

import numpy as np

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
if ALGO_DIR not in sys.path:
    sys.path.insert(0, ALGO_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from mujoco_biped_gym_env import MujocoBipedGymEnv, run_env_self_check  # noqa: E402


def _load_yaml_config(cfg_path: str) -> Dict[str, Any]:
    """加载算法 config.yaml，若缺少 pyyaml 或文件不存在则回退默认参数。"""
    if not os.path.exists(cfg_path):
        return {}
    try:
        import yaml

        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"[配置提示] 读取 {cfg_path} 失败，改用内置默认配置: {exc}")
        return {}


def _extract_rllib_metrics(result: Dict[str, Any]) -> Dict[str, float]:
    """兼容 Ray RLlib 新版 API Stack (env_runners/learners) 与经典栈指标提取。"""
    env_runners = result.get("env_runners") or result.get("sampler_results") or {}
    mean_reward = env_runners.get("episode_return_mean", result.get("episode_reward_mean", 0.0))
    mean_ep_len = env_runners.get("episode_len_mean", result.get("episode_len_mean", 0.0))
    steps_sampled = result.get(
        "num_env_steps_sampled_lifetime",
        result.get("timesteps_total", 0),
    )

    # 提取 Learner 损失统计
    value_loss = 0.0
    surrogate_loss = 0.0
    entropy_loss = 0.0
    learners = result.get("learners") or {}
    policy_stats = learners.get("default_policy") or learners.get("__all_modules__") or {}
    if policy_stats:
        value_loss = float(policy_stats.get("vf_loss", 0.0))
        surrogate_loss = float(policy_stats.get("policy_loss", 0.0))
        entropy_loss = float(policy_stats.get("entropy", 0.0))
    else:
        legacy_stats = (
            result.get("info", {})
            .get("learner", {})
            .get("default_policy", {})
            .get("learner_stats", {})
        )
        value_loss = float(legacy_stats.get("vf_loss", 0.0))
        surrogate_loss = float(legacy_stats.get("policy_loss", 0.0))
        entropy_loss = float(legacy_stats.get("entropy", 0.0))

    return {
        "mean_reward": float(mean_reward if mean_reward is not None and np.isfinite(mean_reward) else 0.0),
        "mean_ep_len": float(mean_ep_len if mean_ep_len is not None and np.isfinite(mean_ep_len) else 0.0),
        "value_loss": value_loss,
        "surrogate_loss": surrogate_loss,
        "entropy_loss": entropy_loss,
        "steps_sampled": int(steps_sampled or 0),
    }


def _call_filtered(fn, **kwargs):
    """按目标方法真实签名过滤参数，平滑兼容 Ray 2.x 各小版本。"""
    sig = inspect.signature(fn)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def _build_ppo_config(
    env_name: str,
    env_cfg: Dict[str, Any],
    hp: Dict[str, Any],
    num_workers: int,
    train_batch_size: int,
    minibatch_size: int,
    num_epochs: int,
    seed: int,
    use_gpu_learner: bool,
):
    """构造兼容 Ray RLlib 新/旧 API 的 PPOConfig 实例。"""
    from ray.rllib.algorithms.ppo import PPOConfig

    cfg = PPOConfig().environment(env=env_name, env_config=env_cfg).framework("torch")

    if hasattr(cfg, "debugging"):
        cfg = cfg.debugging(seed=seed)

    model_cfg = {
        "fcnet_hiddens": list(hp.get("model_fcnet_hiddens", [256, 128, 128])),
        "fcnet_activation": str(hp.get("model_activation", "elu")),
        "vf_share_layers": False,
    }
    lr = float(hp.get("learning_rate", 0.0005))
    is_new_stack = hasattr(cfg, "api_stack") and hasattr(cfg, "learners")
    num_gpus = 1 if use_gpu_learner else 0

    if is_new_stack:
        cfg = cfg.api_stack(
            enable_rl_module_and_learner=True,
            enable_env_runner_and_connector_v2=True,
        )
        cfg = _call_filtered(
            cfg.learners,
            num_learners=0 if num_gpus == 0 else 1,
            num_gpus_per_learner=num_gpus,
        )
        if hasattr(cfg, "env_runners"):
            cfg = _call_filtered(
                cfg.env_runners,
                num_env_runners=num_workers,
                num_envs_per_env_runner=int(hp.get("num_envs_per_env_runner", 1)),
            )
        if hasattr(cfg, "rl_module"):
            cfg = _call_filtered(cfg.rl_module, model_config=model_cfg)
        cfg = _call_filtered(
            cfg.training,
            lr=lr,
            gamma=float(hp.get("gamma", 0.99)),
            lambda_=float(hp.get("gae_lambda", 0.95)),
            clip_param=float(hp.get("clip_param", 0.2)),
            vf_clip_param=float(hp.get("vf_clip_param", 10.0)),
            vf_loss_coeff=float(hp.get("vf_loss_coeff", 1.0)),
            entropy_coeff=float(hp.get("entropy_coef", 0.008)),
            kl_coeff=float(hp.get("kl_coeff", 0.2)),
            kl_target=float(hp.get("kl_target", 0.01)),
            grad_clip=float(hp.get("grad_clip", 1.0)),
            num_epochs=num_epochs,
            train_batch_size_per_learner=train_batch_size,
            minibatch_size=minibatch_size,
        )
    else:
        if hasattr(cfg, "resources"):
            cfg = _call_filtered(cfg.resources, num_gpus=num_gpus)
        if hasattr(cfg, "rollouts"):
            cfg = _call_filtered(
                cfg.rollouts,
                num_rollout_workers=num_workers,
                num_envs_per_worker=int(hp.get("num_envs_per_env_runner", 1)),
            )
        cfg = _call_filtered(
            cfg.training,
            lr=lr,
            gamma=float(hp.get("gamma", 0.99)),
            lambda_=float(hp.get("gae_lambda", 0.95)),
            clip_param=float(hp.get("clip_param", 0.2)),
            vf_clip_param=float(hp.get("vf_clip_param", 10.0)),
            vf_loss_coeff=float(hp.get("vf_loss_coeff", 1.0)),
            entropy_coeff=float(hp.get("entropy_coef", 0.008)),
            kl_coeff=float(hp.get("kl_coeff", 0.2)),
            kl_target=float(hp.get("kl_target", 0.01)),
            grad_clip=float(hp.get("grad_clip", 1.0)),
            num_sgd_iter=num_epochs,
            train_batch_size=train_batch_size,
            sgd_minibatch_size=minibatch_size,
            model=model_cfg,
        )
    return cfg


def main() -> None:
    raw_cfg = _load_yaml_config(os.path.join(ALGO_DIR, "config.yaml"))
    algo_meta = raw_cfg.get("algorithm", {})
    hp = raw_cfg.get("hyperparameters", {})
    env_yaml = raw_cfg.get("environment", {})
    dr_yaml = raw_cfg.get("domain_randomization", {})

    parser = argparse.ArgumentParser(description="03_rllib_ppo_compare Ray RLlib PPO 对比实验")
    parser.add_argument("--run_id", type=str, default="run_g1_rllib_01", help="实验 Run ID")
    parser.add_argument("--smoke", action="store_true", help="快速冒烟测试模式（2 轮小批量）")
    parser.add_argument("--max_iterations", type=int, default=20, help="PPO 训练迭代轮数")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=int(hp.get("num_env_runners", 4)),
        help="CPU 并行采样 EnvRunner 进程数",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=int(hp.get("train_batch_size", 4096)),
        help="每轮采样总步数",
    )
    parser.add_argument(
        "--minibatch_size",
        type=int,
        default=int(hp.get("minibatch_size", 512)),
        help="PPO 小批量大小",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=int(hp.get("num_epochs", 5)),
        help="每轮 PPO SGD Epoch 数",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--no_resume", action="store_true", help="清理旧指标文件重新记录")
    parser.add_argument(
        "--use_gpu_learner",
        action="store_true",
        help="允许 Learner 使用 GPU（默认纯 CPU，避免与后台 4070S 训练冲突）",
    )
    parser.add_argument(
        "--diff",
        type=str,
        default=str(
            algo_meta.get(
                "short_diff",
                "对比基线：用 CPU 多进程 Ray RLlib PPO 替换 GPU 张量化 RSL-RL",
            )
        ),
        help="相对基线的唯一核心改动（简体中文）",
    )
    args = parser.parse_args()

    if args.smoke:
        args.max_iterations = 2
        args.num_workers = 0
        args.train_batch_size = 256
        args.minibatch_size = 64
        args.num_epochs = 2
        if args.run_id == "run_g1_rllib_01":
            args.run_id = "run_g1_rllib_smoke"

    print("=" * 78)
    print(f"[对比基准变化] 当前实验: 03_rllib_ppo_compare ({args.run_id})")
    print(
        f"               运行模式: {'冒烟模式 (--smoke)' if args.smoke else 'CPU 吞吐与收敛基准'} "
        f"| workers={args.num_workers} | batch={args.train_batch_size} | iters={args.max_iterations}"
    )
    print(f"               相比基线唯一改动: {args.diff}")
    print("=" * 78)

    # 优雅探测 ray[rllib] 是否已安装，未安装时绝不自动 pip install
    try:
        import ray
        from ray.tune.registry import register_env
    except ImportError as exc:
        print("\n[优雅降级提示] 检测到当前 Python 环境尚未安装 ray[rllib]：")
        print(f"               导入异常详情: {exc}")
        print("               为避免并发包锁冲突及保护 isaacsim 5.1.0，本脚本不会自动执行 pip install。")
        print("               请在确认无并发 pip 任务后，按如下步骤安全安装：")
        print("                 1) bash algorithms/03_rllib_ppo_compare/install_rllib_safe.sh --check-only")
        print("                 2) bash algorithms/03_rllib_ppo_compare/install_rllib_safe.sh")
        print("\n[前置连通性验证] 先行执行 MujocoBipedGymEnv (student_122) 20 步环境自检...")
        run_env_self_check(20)
        return

    run_dir = os.path.join(ALGO_DIR, "runs", args.run_id)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    logs_dir = os.path.join(run_dir, "logs")
    eval_dir = os.path.join(run_dir, "eval")
    for d in (ckpt_dir, logs_dir, eval_dir):
        os.makedirs(d, exist_ok=True)

    csv_path = os.path.join(logs_dir, "metrics.csv")
    if args.no_resume and os.path.exists(csv_path):
        os.remove(csv_path)

    meta_path = os.path.join(run_dir, "run_meta.json")
    meta: Dict[str, Any] = {
        "algo_id": "03_rllib_ppo_compare",
        "run_id": args.run_id,
        "task": str(env_yaml.get("id", "UnitreeG1MuJoCoStudent122-v0")),
        "display_name": f"{args.run_id}｜Ray RLlib CPU-Worker PPO 对比",
        "short_diff": args.diff,
        "ray_version": str(ray.__version__),
        "num_workers": args.num_workers,
        "train_batch_size": args.train_batch_size,
        "minibatch_size": args.minibatch_size,
        "max_iterations": args.max_iterations,
        "seed": args.seed,
        "use_gpu_learner": args.use_gpu_learner,
        "status": "running",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    env_cfg = {
        "sim_dt": float(env_yaml.get("sim_dt", 0.0025)),
        "decimation": int(env_yaml.get("decimation", 8)),
        "gait_period_sec": float(env_yaml.get("gait_period_sec", 0.8)),
        "max_episode_steps": int(env_yaml.get("max_episode_steps", 1000)),
        "action_clip": float(env_yaml.get("action_clip", 10.0)),
        "domain_randomization": bool(dr_yaml.get("enabled", True)),
        "friction_range": tuple(dr_yaml.get("friction_range", [0.5, 1.25])),
        "payload_mass_range": tuple(dr_yaml.get("payload_mass_kg", [-1.0, 2.0])),
        "cmd_vel_x_range": tuple(dr_yaml.get("cmd_vel_x_range", [0.2, 0.8])),
        "cmd_vel_y_range": tuple(dr_yaml.get("cmd_vel_y_range", [-0.2, 0.2])),
        "cmd_yaw_range": tuple(dr_yaml.get("cmd_yaw_range", [-0.4, 0.4])),
    }

    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)
    env_name = "UnitreeG1MuJoCoStudent122-v0"
    register_env(env_name, lambda cfg: MujocoBipedGymEnv(cfg))

    algo = None
    fps_history = []
    t_start = time.perf_counter()
    prev_total_steps = 0

    try:
        ppo_cfg = _build_ppo_config(
            env_name=env_name,
            env_cfg=env_cfg,
            hp=hp,
            num_workers=args.num_workers,
            train_batch_size=args.train_batch_size,
            minibatch_size=args.minibatch_size,
            num_epochs=args.num_epochs,
            seed=args.seed,
            use_gpu_learner=args.use_gpu_learner,
        )
        algo = ppo_cfg.build()

        write_header = not os.path.exists(csv_path)
        for it in range(args.max_iterations):
            t_iter = time.perf_counter()
            result = algo.train()
            iter_dt = max(1e-6, time.perf_counter() - t_iter)

            stats = _extract_rllib_metrics(result)
            cur_steps = stats["steps_sampled"]
            delta_steps = max(0, cur_steps - prev_total_steps)
            if delta_steps == 0:
                delta_steps = args.train_batch_size
            prev_total_steps = cur_steps

            fps = int(round(delta_steps / iter_dt))
            fps_history.append(fps)

            row = {
                "iter": it,
                "mean_reward": f"{stats['mean_reward']:.4f}",
                "mean_ep_len": f"{stats['mean_ep_len']:.2f}",
                "value_loss": f"{stats['value_loss']:.6f}",
                "surrogate_loss": f"{stats['surrogate_loss']:.6f}",
                "entropy_loss": f"{stats['entropy_loss']:.6f}",
                "action_std": "1.0000",
                "learning_rate": f"{float(hp.get('learning_rate', 0.0005)):.6f}",
                "fps": fps,
                "iter_time_sec": f"{iter_dt:.3f}",
                "steps_total": cur_steps,
            }
            with open(csv_path, "a", newline="", encoding="utf-8") as cf:
                writer = csv.DictWriter(cf, fieldnames=list(row.keys()))
                if write_header:
                    writer.writeheader()
                    write_header = False
                writer.writerow(row)

            print(
                f"  [Iter {it:03d}/{args.max_iterations - 1:03d}] "
                f"reward={stats['mean_reward']:8.3f} | ep_len={stats['mean_ep_len']:6.1f} | "
                f"fps={fps:5d} steps/s | dt={iter_dt:5.2f}s | total_steps={cur_steps}"
            )

        ckpt_res = algo.save(checkpoint_dir=ckpt_dir)
        ckpt_path = str(getattr(getattr(ckpt_res, "checkpoint", ckpt_res), "path", ckpt_dir))
        elapsed_sec = round(time.perf_counter() - t_start, 2)
        mean_fps = int(round(float(np.mean(fps_history)))) if fps_history else 0
        peak_fps = int(max(fps_history)) if fps_history else 0

        meta.update(
            {
                "status": "smoke_passed" if args.smoke else "train_completed",
                "elapsed_sec": elapsed_sec,
                "mean_fps": mean_fps,
                "peak_fps": peak_fps,
                "total_steps": prev_total_steps,
                "checkpoint_path": ckpt_path,
                "metrics_csv": csv_path,
            }
        )
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print("=" * 78)
        print(
            f"[训练完成] 耗时={elapsed_sec}s | 平均吞吐={mean_fps} steps/s | 峰值吞吐={peak_fps} steps/s"
        )
        print(f"           对比参考 (00_baseline_biped_ppo RSL-RL 512envs): 稳态 ~7958 steps/s (峰值 8391+)")
        print(f"           检查点目录: {ckpt_path}")
        print(f"           指标日志:   {csv_path}")
        print("=" * 78)
    finally:
        if algo is not None:
            try:
                algo.stop()
            except Exception:
                pass
        if ray.is_initialized():
            ray.shutdown()


if __name__ == "__main__":
    main()
