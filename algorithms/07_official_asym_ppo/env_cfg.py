"""
07_official_asym_ppo 环境与非对称 PPO 算法配置（Unitree G1 12-DoF）
对齐宇树 unitree_rl_gym / 加速进化 booster_gym 主流开源路线：
  - 单阶段端到端非对称 Actor-Critic PPO（无 Teacher->Student 蒸馏拟合损耗与二阶段切换）
  - Actor 仅输入 188D (47D × 4 帧历史) 零特权机载传感器观测，可直接零样本导出 ONNX
  - Critic 输入 215D (188D 传感器历史 + 27D 地形高程/足端接触力/线速度/摩擦负载特权)
  - 支持 --scene_mode hardened (默认，同 06 延迟/PD/摩擦/微凹凸) 与 --scene_mode flat (同 05 v5 纯平地)
"""
from __future__ import annotations

import importlib.util
import os
import sys

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


def _load_mod(mod_name: str, file_path: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_ALGO05_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "05_g1_12dof_aligned_distill"))
_ALGO06_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "06_sim2real_hardened"))
_MOD05 = _load_mod("_biped_algo05_env_cfg", os.path.join(_ALGO05_DIR, "env_cfg.py"))
_MOD06 = _load_mod("_biped_algo06_env_cfg", os.path.join(_ALGO06_DIR, "env_cfg.py"))

G1FlatAsymEnvCfg = _MOD05.G112TeacherStudentEnvCfg
G1HardenedAsymEnvCfg = _MOD06.G1Sim2RealEnvCfg


def get_asym_ppo_env_cfg(scene_mode: str = "hardened"):
    """按场景模式构造非对称 PPO 环境配置（'hardened' 对标 06，'flat' 对标 05 v5）。"""
    if scene_mode == "hardened":
        return G1HardenedAsymEnvCfg()
    if scene_mode == "flat":
        return G1FlatAsymEnvCfg()
    raise ValueError(f"不支持的 scene_mode={scene_mode}，可选 'hardened' 或 'flat'")


@configclass
class G1OfficialAsymPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """官方单阶段端到端非对称 PPO Runner 配置（总迭代默认 750，与 500T+250S 预算 1:1 对齐）。"""

    num_steps_per_env = 24
    max_iterations = 750
    save_interval = 50
    experiment_name = "07_official_asym_ppo"
    empirical_normalization = False
    obs_groups = {
        "policy": ["student_policy"],
        "critic": ["student_policy", "privileged"],
    }
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
