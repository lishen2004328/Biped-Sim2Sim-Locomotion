"""
08_extreme_terrain_parkour 双路线同台训练与 ONNX 导出主入口
支持 --method asym_ppo (单阶段端到端非对称 PPO) 或 --method distill (Teacher PPO + DAgger 蒸馏)，
两者在相同 800 轮总算力预算、相同 212D 部署输入 (188D 本体历史 + 24D D435i 前向深度栅格) 下公平决胜。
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

parser = argparse.ArgumentParser(description="08_extreme_terrain_parkour 高楼梯/梅花桩双路线对比训练")
parser.add_argument("--method", type=str, required=True, choices=["asym_ppo", "distill"], help="训练路线")
parser.add_argument("--task", type=str, default="parkour", choices=["parkour", "stairs_focus", "parkour_straight"], help="parkour / stairs_focus / parkour_straight(锁偏航1500轮)")
parser.add_argument("--run_id", type=str, default=None, help="实验 Run ID（默认 run_parkour_<method>）")
parser.add_argument("--num_envs", type=int, default=512, help="并行环境数")
parser.add_argument("--max_iters", type=int, default=800, help="asym_ppo 总轮数")
parser.add_argument("--teacher_iters", type=int, default=550, help="distill Phase 1 Teacher 轮数")
parser.add_argument("--student_iters", type=int, default=250, help="distill Phase 2 Student 蒸馏轮数")
parser.add_argument("--seed", type=int, default=42, help="随机种子")
parser.add_argument("--init_ckpt", type=str, default=None, help="热启动预训练权重路径（如 800 轮基础地形模型）")
parser.add_argument("--no_resume", action="store_true", help="禁用断点续训")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
if not args_cli.run_id:
    args_cli.run_id = f"run_parkour_{args_cli.method}"
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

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
    G1ExtremeParkourEnvCfg,
    G1ParkourAsymPPORunnerCfg,
    G1ParkourStraightEnvCfg,
    G1ParkourStudentDistillRunnerCfg,
    G1ParkourTeacherPPORunnerCfg,
    G1StairsFocusEnvCfg,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ENV_ID_MAP = {
    "parkour": ("Isaac-Velocity-ExtremeParkour-UnitreeG1-12DoF-v0", G1ExtremeParkourEnvCfg),
    "stairs_focus": ("Isaac-Velocity-StairsFocus-UnitreeG1-12DoF-v0", G1StairsFocusEnvCfg),
    "parkour_straight": ("Isaac-Velocity-ParkourStraight-UnitreeG1-12DoF-v0", G1ParkourStraightEnvCfg),
}
for _tkey, (_eid, _ecfg) in ENV_ID_MAP.items():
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
    main_loss = loss_dict.get("behavior", loss_dict.get("surrogate", 0.0))
    val_loss = loss_dict.get("value_function", 0.0)
    # 尽量捕获课程地形平均难度级别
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
        "primary_loss": f"{float(main_loss):.6f}",
        "value_loss": f"{float(val_loss):.6f}",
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


class CsvOnPolicyRunner(OnPolicyRunner):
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


class CsvDistillRunner(DistillationRunner):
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
    teacher_dir = os.path.join(run_dir, "teacher_checkpoints")
    logs_dir = os.path.join(run_dir, "logs")
    eval_dir = os.path.join(run_dir, "eval")
    for d in (ckpt_dir, teacher_dir, logs_dir, eval_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 80)
    print(f"[08_extreme_terrain_parkour] Run={args_cli.run_id} | Task={args_cli.task} | Method={args_cli.method} | Envs={args_cli.num_envs}")
    print("=" * 80)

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
    teacher_csv = os.path.join(logs_dir, "teacher_metrics.csv")
    if args_cli.no_resume:
        for p in (metrics_csv, teacher_csv):
            if os.path.exists(p):
                os.remove(p)

    if args_cli.method == "asym_ppo":
        runner_cfg = G1ParkourAsymPPORunnerCfg()
        runner_cfg.seed = args_cli.seed
        runner_cfg.device = device
        runner_cfg.max_iterations = args_cli.max_iters
        runner_cfg.save_interval = max(1, min(50, args_cli.max_iters))
        runner_cfg.run_name = args_cli.run_id
        dump_yaml(os.path.join(logs_dir, "agent.yaml"), runner_cfg)

        runner = CsvOnPolicyRunner(vec_env, runner_cfg.to_dict(), log_dir=ckpt_dir, device=device, csv_path=metrics_csv)
        prev = None if args_cli.no_resume else _find_latest_ckpt(ckpt_dir)
        if prev:
            runner.load(prev)
        elif args_cli.init_ckpt:
            print(f"[热启动] 加载基础地形权重并重设迭代起点: {args_cli.init_ckpt}")
            runner.load(args_cli.init_ckpt, load_optimizer=False)
            runner.current_learning_iteration = 0
        runner.learn(num_learning_iterations=args_cli.max_iters, init_at_random_ep_len=True)
        elapsed_sec = round(time.time() - t0, 2)

        policy_nn = runner.alg.policy
        normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
        onnx_name = "g1_parkour_asym_ppo.onnx"
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=ckpt_dir, filename="g1_parkour_asym_ppo.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=ckpt_dir, filename=onnx_name)
        onnx_path = os.path.join(ckpt_dir, onnx_name)
        deploy_dim = int(policy_nn.actor[0].in_features)
        priv_dim = int(policy_nn.critic[0].in_features)
        max_diff = _verify_onnx(policy_nn.actor, normalizer, onnx_path, obs_dim=deploy_dim)
        short_diff = (
            "单进程 1500 轮锁偏航端到端非对称 PPO (全局 L2 偏航抑制 + Actor 212D 含 D435i)"
            if args_cli.task == "parkour_straight"
            else "端到端非对称 PPO (Actor 212D 含 D435i / Critic 239D 特权) @ 高楼梯+梅花桩"
        )
    else:
        t_cfg = G1ParkourTeacherPPORunnerCfg()
        t_cfg.seed = args_cli.seed
        t_cfg.device = device
        t_cfg.max_iterations = args_cli.teacher_iters
        t_cfg.save_interval = max(1, min(50, args_cli.teacher_iters))
        t_cfg.run_name = f"{args_cli.run_id}_teacher"
        dump_yaml(os.path.join(logs_dir, "teacher_agent.yaml"), t_cfg)

        t_runner = CsvOnPolicyRunner(vec_env, t_cfg.to_dict(), log_dir=teacher_dir, device=device, csv_path=teacher_csv)
        if not args_cli.no_resume:
            prev_t = _find_latest_ckpt(teacher_dir)
            if prev_t:
                t_runner.load(prev_t)
        if args_cli.teacher_iters > 0:
            t_runner.learn(num_learning_iterations=args_cli.teacher_iters, init_at_random_ep_len=True)
        teacher_ckpt = _find_latest_ckpt(teacher_dir)

        s_cfg = G1ParkourStudentDistillRunnerCfg()
        s_cfg.seed = args_cli.seed
        s_cfg.device = device
        s_cfg.max_iterations = args_cli.student_iters
        s_cfg.save_interval = max(1, min(50, args_cli.student_iters))
        s_cfg.run_name = f"{args_cli.run_id}_student"
        dump_yaml(os.path.join(logs_dir, "student_agent.yaml"), s_cfg)

        s_runner = CsvDistillRunner(vec_env, s_cfg.to_dict(), log_dir=ckpt_dir, device=device, csv_path=metrics_csv)
        prev_s = None if args_cli.no_resume else _find_latest_ckpt(ckpt_dir)
        s_runner.load(prev_s if prev_s else teacher_ckpt)
        s_runner.learn(num_learning_iterations=args_cli.student_iters, init_at_random_ep_len=True)
        elapsed_sec = round(time.time() - t0, 2)

        policy_nn = s_runner.alg.policy
        normalizer = getattr(policy_nn, "student_obs_normalizer", None)
        onnx_name = "g1_parkour_distill.onnx"
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=ckpt_dir, filename="g1_parkour_distill.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=ckpt_dir, filename=onnx_name)
        onnx_path = os.path.join(ckpt_dir, onnx_name)
        deploy_dim = int(policy_nn.student[0].in_features)
        priv_dim = int(policy_nn.teacher[0].in_features)
        max_diff = _verify_onnx(policy_nn.student, normalizer, onnx_path, obs_dim=deploy_dim)
        short_diff = "两阶段特权蒸馏 (Teacher 239D -> Student 212D 含 D435i) @ 高楼梯+梅花桩"

    meta = {
        "algo_id": "08_extreme_terrain_parkour",
        "run_id": args_cli.run_id,
        "task": args_cli.task,
        "method": args_cli.method,
        "robot": "unitree_g1_12dof",
        "display_name": f"{args_cli.run_id}｜G1 极限地形 ({args_cli.task} · {args_cli.method})",
        "short_diff": short_diff,
        "d435i_offset_x": 0.55,
        "num_envs": args_cli.num_envs,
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
    print(f"[DONE] {args_cli.run_id} 训练完成 | 耗时={elapsed_sec}s | ONNX={onnx_path} (diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
