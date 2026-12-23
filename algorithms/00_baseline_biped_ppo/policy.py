"""
00_baseline_biped_ppo 策略网络架构定义
采用非对称 Teacher-Student Actor-Critic：
- Actor 仅接收真实传感器观测 (47维: IMU + 指令 + 关节编解码器 + 步态时钟)
- Critic 额外接收特权物理信息 (70维: + 线速度 + 地形高程 + 足端接触力 + 摩擦/负载)
"""
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.models.actor_critic import AsymmetricActorCritic


class BipedBaselinePolicy(AsymmetricActorCritic):
    def __init__(self, student_obs_dim: int = 47, teacher_obs_dim: int = 70, action_dim: int = 12):
        super().__init__(
            student_obs_dim=student_obs_dim,
            teacher_obs_dim=teacher_obs_dim,
            action_dim=action_dim,
            actor_hidden=(256, 128, 128),
            critic_hidden=(512, 256, 128),
        )
