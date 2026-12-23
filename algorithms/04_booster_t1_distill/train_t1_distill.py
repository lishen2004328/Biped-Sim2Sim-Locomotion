"""
04_booster_t1_distill 两阶段训练与零特权 ONNX 导出主入口（Booster T1 12-DoF）
Phase 1: 在强 Domain Randomization 下用 74 维特权融合观测训练 Teacher PPO (OnPolicyRunner)
Phase 2: 用 DAgger 在线蒸馏 (DistillationRunner) 将 Teacher 知识迁移至 47 维零特权 Student
导出产物: runs/<run_id>/checkpoints/t1_student_policy.onnx (严格仅接收 47 维真实传感器观测)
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

parser = argparse.ArgumentParser(description="04_booster_t1_distill Booster T1 两阶段特权蒸馏训练")
parser.add_argument("--run_id", type=str, default="run_t1_distill_01", help="实验 Run ID")
parser.add_argument("--num_envs", type=int, default=512, help="并行环境数")
parser.add_argument("--teacher_iters", type=int, default=500, help="Phase 1 Teacher PPO 训练轮数")
parser.add_argument("--student_iters", type=int, default=250, help="Phase 2 Student 蒸馏轮数")
parser.add_argument("--seed", type=int, default=42, help="随机种子")
parser.add_argument("--teacher_ckpt", type=str, default=None, help="直接指定已有 Teacher checkpoint 跳过 Phase 1")
parser.add_argument("--no_resume", action="store_true", help="禁用自动断点续训")
parser.add_argument(
    "--diff",
    type=str,
    default="接入Booster T1官方12-DoF URDF资产 + 47维零特权非对称蒸馏 + 周期步态相位奖 + 强域随机化",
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
    T1StudentDistillRunnerCfg,
    T1TeacherPPORunnerCfg,
    T1TeacherStudentEnvCfg,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ENV_ID = "Isaac-Velocity-Flat-BoosterT1-v0"
if ENV_ID not in gym.envs.registry:
    gym.register(
        id=ENV_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": T1TeacherStudentEnvCfg},
    )


def _write_csv_row(csv_path: str, locs: dict, num_steps: int, num_envs: int, action_std_val: float, lr: float):
    """将单轮训练指标追加写入 CSV 日志文件。"""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path)
    loss_dict = locs.get("loss_dict", {})
    rew_buf = locs.get("rewbuffer", [])
    len_buf = locs.get("lenbuffer", [])
    dt = max(1e-3, locs["collection_time"] + locs["learn_time"])
    main_loss = loss_dict.get("behavior", loss_dict.get("surrogate", 0.0))
    val_loss = loss_dict.get("value_function", 0.0)
    row = {
        "iter": int(locs["it"]),
        "mean_reward": f"{statistics.mean(rew_buf):.4f}" if len(rew_buf) > 0 else "0.0",
        "mean_ep_len": f"{statistics.mean(len_buf):.2f}" if len(len_buf) > 0 else "0.0",
        "primary_loss": f"{float(main_loss):.6f}",
        "value_loss": f"{float(val_loss):.6f}",
        "action_std": f"{float(action_std_val):.4f}",
        "learning_rate": f"{float(lr):.6f}",
        "fps": int((num_steps * num_envs) / dt),
    }
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class CsvTeacherRunner(OnPolicyRunner):
    """自动记录 Teacher PPO 训练指标的 Runner 包装器。"""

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
    """自动记录 Student DAgger 蒸馏指标的 Runner 包装器。"""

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


def _verify_student_onnx(policy_nn, normalizer, onnx_path: str, obs_dim: int, atol: float = 1e-5) -> float:
    """校验导出的 Student ONNX 模型与 PyTorch 前向数值一致性。"""
    student_cpu = policy_nn.student.cpu().eval()
    norm_cpu = normalizer.cpu().eval() if normalizer is not None else torch.nn.Identity()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    max_diff = 0.0
    for _ in range(4):
        dummy = torch.randn(1, obs_dim, dtype=torch.float32, device="cpu")
        with torch.no_grad():
            torch_out = student_cpu(norm_cpu(dummy)).numpy()
        ort_out = sess.run([out_name], {in_name: dummy.numpy()})[0]
        max_diff = max(max_diff, float(np.max(np.abs(torch_out - ort_out))))
    if max_diff > atol:
        raise ValueError(f"Student ONNX 校验误差超限: {max_diff:.2e} > {atol:.2e}")
    return max_diff


def main():
    run_dir = os.path.join(ALGO_DIR, "runs", args_cli.run_id)
    teacher_dir = os.path.join(run_dir, "teacher_checkpoints")
    student_dir = os.path.join(run_dir, "checkpoints")
    logs_dir = os.path.join(run_dir, "logs")
    eval_dir = os.path.join(run_dir, "eval")
    for d in (teacher_dir, student_dir, logs_dir, eval_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 78)
    print(f"[对比基准变化] 当前实验: 04_booster_t1_distill ({args_cli.run_id})")
    print(f"               资产: Booster T1 12-DoF (URDF) | Teacher={args_cli.teacher_iters} | Student={args_cli.student_iters} | envs={args_cli.num_envs}")
    print(f"               相比基线唯一改动: {args_cli.diff}")
    print("=" * 78)

    device = args_cli.device if args_cli.device else "cuda:0"
    env_cfg = T1TeacherStudentEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = device
    env_cfg.seed = args_cli.seed
    env_cfg.log_dir = logs_dir

    t0 = time.time()
    env = gym.make(ENV_ID, cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=None)

    teacher_csv = os.path.join(logs_dir, "teacher_metrics.csv")
    student_csv = os.path.join(logs_dir, "metrics.csv")
    if args_cli.no_resume:
        for p in (teacher_csv, student_csv):
            if os.path.exists(p):
                os.remove(p)

    # ------------------------------------------------------------------
    # Phase 1: Teacher PPO（74 维特权融合观测：47 传感器 + 27 特权物理量）
    # ------------------------------------------------------------------
    teacher_cfg = T1TeacherPPORunnerCfg()
    teacher_cfg.seed = args_cli.seed
    teacher_cfg.device = device
    teacher_cfg.max_iterations = args_cli.teacher_iters
    teacher_cfg.save_interval = max(1, min(50, args_cli.teacher_iters))
    teacher_cfg.run_name = f"{args_cli.run_id}_teacher"
    dump_yaml(os.path.join(logs_dir, "env.yaml"), env_cfg)
    dump_yaml(os.path.join(logs_dir, "teacher_agent.yaml"), teacher_cfg)

    teacher_ckpt = args_cli.teacher_ckpt
    if teacher_ckpt is None:
        teacher_runner = CsvTeacherRunner(
            vec_env, teacher_cfg.to_dict(), log_dir=teacher_dir, device=device, csv_path=teacher_csv
        )
        if not args_cli.no_resume:
            prev_t = _find_latest_ckpt(teacher_dir)
            if prev_t:
                print(f"[Phase 1 断点续训] 加载 Teacher 检查点: {prev_t}")
                teacher_runner.load(prev_t)
        if args_cli.teacher_iters > 0:
            print("[Phase 1] 开始训练 Booster T1 Teacher PPO（含地形高程+双足接触力+摩擦/负载特权）...")
            teacher_runner.learn(num_learning_iterations=args_cli.teacher_iters, init_at_random_ep_len=True)
        teacher_ckpt = _find_latest_ckpt(teacher_dir)
        if not teacher_ckpt:
            raise RuntimeError("Phase 1 未生成有效的 Teacher checkpoint")

    print(f"[Phase 1 完成] 使用 Teacher 权重进入蒸馏: {teacher_ckpt}")

    # ------------------------------------------------------------------
    # Phase 2: Student 在线 DAgger 蒸馏（47 维零特权真实传感器观测）
    # ------------------------------------------------------------------
    distill_cfg = T1StudentDistillRunnerCfg()
    distill_cfg.seed = args_cli.seed
    distill_cfg.device = device
    distill_cfg.max_iterations = args_cli.student_iters
    distill_cfg.save_interval = max(1, min(50, args_cli.student_iters))
    distill_cfg.run_name = f"{args_cli.run_id}_student"
    dump_yaml(os.path.join(logs_dir, "student_agent.yaml"), distill_cfg)

    distill_runner = CsvDistillRunner(
        vec_env, distill_cfg.to_dict(), log_dir=student_dir, device=device, csv_path=student_csv
    )
    prev_s = None if args_cli.no_resume else _find_latest_ckpt(student_dir)
    if prev_s:
        print(f"[Phase 2 断点续训] 加载 Student-Teacher 蒸馏检查点: {prev_s}")
        distill_runner.load(prev_s)
    else:
        print(f"[Phase 2 初始化] 从 Teacher 权重装载并冻结教师网络: {teacher_ckpt}")
        distill_runner.load(teacher_ckpt)

    print("[Phase 2] 开始在线 DAgger 蒸馏（Student 仅输入 47 维零特权真实传感器 + 步态时钟）...")
    distill_runner.learn(num_learning_iterations=args_cli.student_iters, init_at_random_ep_len=True)
    elapsed_sec = round(time.time() - t0, 2)

    # 导出零特权 Student ONNX (47 -> 12)
    policy_nn = distill_runner.alg.policy
    normalizer = getattr(policy_nn, "student_obs_normalizer", None)
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=student_dir, filename="t1_student_policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=student_dir, filename="t1_student_policy.onnx")
    onnx_path = os.path.join(student_dir, "t1_student_policy.onnx")

    student_obs_dim = int(policy_nn.student[0].in_features)
    action_dim = int(policy_nn.student[-1].out_features)
    max_diff = _verify_student_onnx(policy_nn, normalizer, onnx_path, obs_dim=student_obs_dim)

    meta = {
        "algo_id": "04_booster_t1_distill",
        "run_id": args_cli.run_id,
        "robot": "booster_t1_12dof",
        "display_name": f"{args_cli.run_id}｜Booster T1 非对称特权蒸馏 + 步态相位奖",
        "short_diff": args_cli.diff,
        "num_envs": args_cli.num_envs,
        "teacher_iters": args_cli.teacher_iters,
        "student_iters": args_cli.student_iters,
        "seed": args_cli.seed,
        "status": "train_onnx_passed",
        "elapsed_sec": elapsed_sec,
        "student_obs_dim": student_obs_dim,
        "action_dim": action_dim,
        "action_scale": float(env_cfg.actions.joint_pos.scale),
        "gait_period": float(env_cfg.observations.policy.gait_phase.params.get("period", 0.6)),
        "teacher_ckpt": teacher_ckpt,
        "onnx_path": onnx_path,
        "onnx_max_diff": max_diff,
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("=" * 78)
    print(f"[Stage 2 蒸馏完成] 总耗时={elapsed_sec}s | student_obs_dim={student_obs_dim} | action_dim={action_dim}")
    print(f"                   零特权 ONNX: {onnx_path} | max_abs_diff={max_diff:.2e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)