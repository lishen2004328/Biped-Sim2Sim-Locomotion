"""
非对称 Teacher-Student Actor-Critic 基础构件 (L1 共享模型层)
Actor 仅接收真实传感器观测 (Student Obs)；Critic 接收包含特权物理信息的 Teacher Obs。
"""
import torch
import torch.nn as nn
from typing import Sequence


def build_mlp(in_dim: int, out_dim: int, hidden_dims: Sequence[int], activation=nn.ELU) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.LayerNorm(h))
        layers.append(activation())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class AsymmetricActorCritic(nn.Module):
    """非对称特权信息 Actor-Critic 网络。"""

    def __init__(
        self,
        student_obs_dim: int = 47,
        teacher_obs_dim: int = 70,
        action_dim: int = 12,
        actor_hidden: Sequence[int] = (256, 128, 128),
        critic_hidden: Sequence[int] = (512, 256, 128),
    ):
        super().__init__()
        self.actor = build_mlp(student_obs_dim, action_dim, actor_hidden)
        self.critic = build_mlp(teacher_obs_dim, 1, critic_hidden)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def act_inference(self, student_obs: torch.Tensor) -> torch.Tensor:
        """零特权确定性推理接口（供 ONNX 导出与 MuJoCo 部署使用）。"""
        return torch.tanh(self.actor(student_obs))

    def evaluate(self, teacher_obs: torch.Tensor) -> torch.Tensor:
        """特权价值估计接口（仅训练阶段使用）。"""
        return self.critic(teacher_obs)

    def forward(self, student_obs: torch.Tensor, teacher_obs: torch.Tensor):
        return self.act_inference(student_obs), self.evaluate(teacher_obs)
