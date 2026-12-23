"""
06_sim2real_hardened 环境与训练配置（Unitree G1 12-DoF）
基于 05_g1_12dof_aligned_distill (v5 0.60s 挺拔自然步态)，严格注入真机落地三大物理鸿沟：
  1. 10~25 ms (2~5 物理亚步 @ 5ms/step) 随机通信与推理控制延迟队列
  2. 执行器 PD 增益 (±15% Kp/Kd) + 关节静摩擦 (0.05~0.45 Nm) + 转子惯量 (±15%) 随机扰动
  3. ±2.0 cm 微凹凸随机起伏 + 0~4° 缓坡地形 (Teacher 持有 height_scanner，Student 保持 188D 盲走)
"""
from __future__ import annotations

from collections.abc import Sequence
import importlib.util
import os
import sys

import torch

import isaaclab.envs.mdp as core_mdp
import isaaclab.terrains as terrain_gen
from isaaclab.managers import ActionTerm, ActionTermCfg, EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass


def _load_05_env_cfg():
    base_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "05_g1_12dof_aligned_distill", "env_cfg.py")
    )
    mod_name = "_biped_algo05_env_cfg"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, base_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_BASE05 = _load_05_env_cfg()
G112TeacherStudentEnvCfg = _BASE05.G112TeacherStudentEnvCfg
G1Sim2RealTeacherPPORunnerCfg = _BASE05.G112TeacherPPORunnerCfg
G1Sim2RealStudentDistillRunnerCfg = _BASE05.G112StudentDistillRunnerCfg


class DelayedJointPositionAction(core_mdp.JointPositionAction):
    """在每个物理亚步(5ms)精准注入 10~25ms (2~5 substeps) 控制延迟的关节位置执行器。"""

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        lo, hi = cfg.delay_substeps_range
        if lo < 0 or hi < lo or hi > 7:
            raise ValueError(f"delay_substeps_range 非法: {(lo, hi)}，允许范围 [0, 7]")
        self._delay_min = int(lo)
        self._delay_max = int(hi)

        if isinstance(self._offset, torch.Tensor):
            init_pos = self._offset.clone()
        else:
            init_pos = torch.full((self.num_envs, self.action_dim), float(self._offset), device=self.device)
        self._default_pos_buf = init_pos

        # 保留最近 3 帧控制指令: [k-2, k-1, k]
        self._target_history = init_pos.unsqueeze(1).repeat(1, 3, 1).clone()
        self._delay_substeps = torch.randint(
            self._delay_min, self._delay_max + 1, (self.num_envs,), device=self.device
        )
        self._env_ids_arange = torch.arange(self.num_envs, device=self.device)
        self._substep_idx = 0

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        self._target_history = torch.cat(
            [self._target_history[:, 1:, :], self._processed_actions.unsqueeze(1)], dim=1
        )
        self._substep_idx = 0

    def apply_actions(self):
        # 对延迟 d 个亚步的命令：在第 substep_idx 个亚步应执行 age = d - substep_idx 亚步前下发的指令
        frames_ago = torch.clamp((self._delay_substeps - self._substep_idx + 3) // 4, min=0, max=2)
        hist_idx = 2 - frames_ago
        delayed_targets = self._target_history[self._env_ids_arange, hist_idx]
        self._asset.set_joint_position_target(delayed_targets, joint_ids=self._joint_ids)
        self._substep_idx += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            ids = slice(None)
            count = self.num_envs
        else:
            ids = env_ids
            count = len(env_ids)
        self._target_history[ids] = self._default_pos_buf[ids].unsqueeze(1).expand(-1, 3, -1)
        self._delay_substeps[ids] = torch.randint(
            self._delay_min, self._delay_max + 1, (count,), device=self.device
        )
        self._substep_idx = 0


@configclass
class DelayedJointPositionActionCfg(core_mdp.JointPositionActionCfg):
    """带亚步随机控制延迟的关节位置 Action 配置。"""

    class_type: type[ActionTerm] = DelayedJointPositionAction
    delay_substeps_range: tuple[int, int] = (2, 5)  # 2~5 * 5ms = 10~25ms 延迟


MICRO_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=6,
    num_cols=6,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={
        "micro_bumps": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.65,
            noise_range=(-0.02, 0.02),
            noise_step=0.005,
            border_width=0.25,
        ),
        "gentle_slopes": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.35,
            slope_range=(0.0, 0.07),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)


@configclass
class G1Sim2RealEnvCfg(G112TeacherStudentEnvCfg):
    """Sim-to-Real 全域加固环境配置（10~25ms 延迟 + PD/摩擦随机化 + 微凹凸地形）。"""

    def __post_init__(self):
        super().__post_init__()

        # 1. 注入 10~25 ms 亚步随机控制延迟 (sim.dt = 0.005s, 2~5 substeps)
        orig_act = self.actions.joint_pos
        self.actions.joint_pos = DelayedJointPositionActionCfg(
            asset_name=orig_act.asset_name,
            joint_names=orig_act.joint_names,
            scale=orig_act.scale,
            use_default_offset=orig_act.use_default_offset,
            preserve_order=orig_act.preserve_order,
            delay_substeps_range=(2, 5),
        )

        # 2. 启用微凹凸与小斜坡地形（Teacher 通过 height_scanner 感知，Student 保持 188D 盲走）
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = MICRO_ROUGH_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None

        # 初始站姿抬升 +2.5cm，防止落于微凹凸波峰处发生出生穿地
        if hasattr(self.events, "reset_base") and isinstance(self.events.reset_base.params, dict):
            pose_range = dict(self.events.reset_base.params.get("pose_range", {}))
            pose_range["z"] = (0.02, 0.03)
            self.events.reset_base.params["pose_range"] = pose_range

        # 3. 注入执行器 PD 增益 (±15%)、关节静摩擦 (0.05~0.45 Nm) 与转子惯量 (±15%) 域随机化
        self.events.randomize_pd_gains = EventTerm(
            func=core_mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.85, 1.15),
                "damping_distribution_params": (0.85, 1.15),
                "operation": "scale",
                "distribution": "uniform",
            },
        )
        self.events.randomize_joint_friction = EventTerm(
            func=core_mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "friction_distribution_params": (0.05, 0.45),
                "operation": "add",
                "distribution": "uniform",
            },
        )
        self.events.randomize_joint_armature = EventTerm(
            func=core_mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "armature_distribution_params": (0.85, 1.15),
                "operation": "scale",
                "distribution": "uniform",
            },
        )
