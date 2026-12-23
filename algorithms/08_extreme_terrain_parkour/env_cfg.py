"""
08_extreme_terrain_parkour 环境与双路线对比配置（Unitree G1 12-DoF）
场景：高楼梯上下行 (5~16cm) + 离散深坑梅花桩 (gap 8~22cm, holes_depth=-0.35m) 课程学习
观测分工：
  - 部署端 (Actor / Student, 212D):
      1) student_policy (188D = 47D × 4 帧本体历史)
      2) d435i_scan (24D = 6×4 前向局部带噪深度栅格，offset=(0.55, 0, 20), ±2.5cm 测量噪声)
  - 特权端 (Teacher / Critic, 239D):
      在 212D 基础上拼接 privileged (27D = 线速度 + 全周精确高程 + 足底接触力 + 摩擦/质量)
"""
from __future__ import annotations

import importlib.util
import os
import sys

import torch

import isaaclab.envs.mdp as core_mdp
import isaaclab.terrains as terrain_gen
from isaaclab.managers import (
    CurriculumTermCfg as CurrTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_rl.rsl_rl import (
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vel_mdp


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

G112TeacherStudentEnvCfg = _MOD05.G112TeacherStudentEnvCfg
DelayedJointPositionActionCfg = _MOD06.DelayedJointPositionActionCfg


def rel_base_height_below_min(
    env,
    minimum_rel_height: float = 0.40,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """相对脚下地形高度的防掉坑/跌倒终止条件（适配上下楼梯，不因世界 Z 降低误杀）。"""
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    hits_z = sensor.data.ray_hits_w[..., 2]
    valid = torch.isfinite(hits_z)
    ground_z = torch.where(valid, hits_z, torch.zeros_like(hits_z)).sum(dim=1) / torch.clamp(
        valid.sum(dim=1), min=1
    )
    all_miss = valid.sum(dim=1) == 0
    return ((asset.data.root_pos_w[:, 2] - ground_z) < minimum_rel_height) | all_miss


def feet_stumble_penalty(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """惩罚脚尖水平踢撞楼梯立面或桩边缘（|F_xy| > 2.5 |F_z| + 5N）。"""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    f_xy = torch.norm(forces[..., :2], dim=-1)
    f_z = torch.abs(forces[..., 2])
    return torch.any(f_xy > 2.5 * f_z + 5.0, dim=1).float()


def ang_vel_z_tracking_l2(
    env,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """全局无饱和 L2 偏航追踪惩罚，防止高误差下 exp 核梯度消失诱发大幅偏航绕路。"""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    return torch.square(cmd[:, 2] - asset.data.root_ang_vel_b[:, 2])


EXTREME_PARKOUR_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=8,
    num_cols=8,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.40,
            step_height_range=(0.05, 0.16),
            step_width=0.32,
            platform_width=1.8,
            border_width=0.5,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.05, 0.15),
            step_width=0.32,
            platform_width=1.8,
            border_width=0.5,
            holes=False,
        ),
        "stepping_stones": terrain_gen.HfSteppingStonesTerrainCfg(
            proportion=0.35,
            stone_height_max=0.05,
            stone_width_range=(0.35, 0.65),
            stone_distance_range=(0.08, 0.22),
            holes_depth=-0.35,
            platform_width=1.8,
            border_width=0.5,
        ),
    },
)


STAIRS_FOCUS_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=15.0,
    num_rows=6,
    num_cols=6,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.55,
            step_height_range=(0.06, 0.16),
            step_width=0.32,
            platform_width=1.8,
            border_width=0.5,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.45,
            step_height_range=(0.06, 0.16),
            step_width=0.32,
            platform_width=1.8,
            border_width=0.5,
            holes=False,
        ),
    },
)


@configclass
class D435iLocalScanCfg(ObsGroup):
    """模拟机载 RealSense D435i 前向局部高程栅格 (6×4 = 24 维，含 ±2.5cm 深度测量噪声)。"""

    height_scan = ObsTerm(
        func=core_mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("d435i_scanner"), "offset": 0.5},
        noise=Unoise(n_min=-0.025, n_max=0.025),
        clip=(-1.0, 1.0),
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True
        self.history_length = 1


@configclass
class G1ExtremeParkourEnvCfg(G112TeacherStudentEnvCfg):
    """G1 12-DoF 爬高楼梯 + 梅花桩极限地形对比环境。"""

    def __post_init__(self):
        super().__post_init__()

        # 1. 开启 8x8 课程极限地形（高楼梯 + 梅花桩）
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = EXTREME_PARKOUR_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 1
        self.curriculum.terrain_levels = CurrTerm(func=vel_mdp.terrain_levels_vel)

        # 2. 注入 10~20 ms 真机控制延迟 (2~4 亚步 @ 5ms)
        orig_act = self.actions.joint_pos
        self.actions.joint_pos = DelayedJointPositionActionCfg(
            asset_name=orig_act.asset_name,
            joint_names=orig_act.joint_names,
            scale=orig_act.scale,
            use_default_offset=orig_act.use_default_offset,
            preserve_order=orig_act.preserve_order,
            delay_substeps_range=(2, 4),
        )

        # 3. 挂载前向局部机载 D435i 扫描器 (offset=(0.55, 0, 20), 0.75×0.45m, 分辨率 0.15 -> 6×4 = 24 点)
        self.scene.d435i_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/pelvis",
            offset=RayCasterCfg.OffsetCfg(pos=(0.55, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.15, size=[0.75, 0.45]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.scene.d435i_scanner.update_period = self.decimation * self.sim.dt
        self.observations.d435i_scan = D435iLocalScanCfg()

        # 4. 出生落在中心 1.8m 安全起步平台，向前指令为主确保正向面对楼梯与梅花桩
        if hasattr(self.events, "reset_base") and isinstance(self.events.reset_base.params, dict):
            self.events.reset_base.params["pose_range"] = {
                "x": (-0.25, 0.25),
                "y": (-0.25, 0.25),
                "z": (0.01, 0.02),
                "yaw": (-3.14, 3.14),
            }
        self.commands.base_velocity.ranges.lin_vel_x = (0.45, 0.90)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.20, 0.20)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.50, 0.50)

        # 5. 修复上下楼梯时的垂直惩罚与相对地形跌倒判定
        self.rewards.lin_vel_z_l2.weight = -0.20
        self.rewards.feet_air_time.weight = 1.0
        self.rewards.feet_air_time.params["threshold"] = 0.20
        self.rewards.both_feet_air.weight = -3.0
        self.rewards.gait_joint_target.weight = 0.40  # 留足抬腿跨 16cm 高台阶自由度
        self.rewards.flat_orientation_l2.weight = -3.0
        self.rewards.feet_stumble = RewTerm(
            func=feet_stumble_penalty,
            weight=-1.5,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
        )

        # 相对地面高度防跌倒，支持爬升/下降多层楼梯
        self.terminations.base_height = DoneTerm(
            func=rel_base_height_below_min,
            params={"minimum_rel_height": 0.40},
        )
        self.terminations.bad_orientation = DoneTerm(
            func=core_mdp.bad_orientation,
            params={"limit_angle": 1.05},
        )


@configclass
class G1StairsFocusEnvCfg(G1ExtremeParkourEnvCfg):
    """专项高楼梯上下行强化环境：聚焦纯上下楼梯课程 + 强锁偏航直行防绕路。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS_FOCUS_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 2
        # 保持 d435i_scanner offset_x=0.55 与热启动底盘特征严格对齐
        self.rewards.track_ang_vel_z_exp.weight = 3.5
        self.commands.base_velocity.ranges.lin_vel_y = (-0.10, 0.10)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.25, 0.25)
        self.terminations.base_height = DoneTerm(
            func=rel_base_height_below_min,
            params={"minimum_rel_height": 0.34},
        )


@configclass
class G1ParkourStraightEnvCfg(G1ExtremeParkourEnvCfg):
    """1500 轮一镜到底全地形抗偏航强化环境：保持高楼梯+梅花桩全拓扑 + 温和 L2 防偏航漂移。"""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (0.45, 0.90)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.10, 0.10)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.25, 0.25)
        self.rewards.track_lin_vel_xy_exp.weight = 4.0
        self.rewards.track_ang_vel_z_exp.weight = 2.0
        self.rewards.ang_vel_z_err_l2 = RewTerm(
            func=ang_vel_z_tracking_l2,
            weight=-0.15,
            params={"command_name": "base_velocity"},
        )
        self.terminations.base_height = DoneTerm(
            func=rel_base_height_below_min,
            params={"minimum_rel_height": 0.36},
        )


@configclass
class G1ParkourAsymPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """路线 A：单阶段端到端非对称 PPO (Actor=212D 含 D435i, Critic=239D 含特权)。"""

    num_steps_per_env = 24
    max_iterations = 800
    save_interval = 50
    experiment_name = "08_parkour_asym_ppo"
    empirical_normalization = False
    obs_groups = {
        "policy": ["student_policy", "d435i_scan"],
        "critic": ["student_policy", "d435i_scan", "privileged"],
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


@configclass
class G1ParkourTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """路线 B Phase 1：全知特权 Teacher PPO (239D)。"""

    num_steps_per_env = 24
    max_iterations = 550
    save_interval = 50
    experiment_name = "08_parkour_teacher"
    empirical_normalization = False
    obs_groups = {
        "policy": ["student_policy", "d435i_scan", "privileged"],
        "critic": ["student_policy", "d435i_scan", "privileged"],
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


@configclass
class G1ParkourStudentDistillRunnerCfg(RslRlDistillationRunnerCfg):
    """路线 B Phase 2：在线 DAgger 蒸馏至 212D 机载传感策略。"""

    num_steps_per_env = 24
    max_iterations = 250
    save_interval = 50
    experiment_name = "08_parkour_distill"
    empirical_normalization = False
    obs_groups = {
        "policy": ["student_policy", "d435i_scan"],
        "teacher": ["student_policy", "d435i_scan", "privileged"],
    }
    policy = RslRlDistillationStudentTeacherCfg(
        init_noise_std=0.1,
        noise_std_type="scalar",
        student_obs_normalization=False,
        teacher_obs_normalization=False,
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = {
        "class_name": "Distillation",
        "num_learning_epochs": 5,
        "learning_rate": 1.0e-3,
        "gradient_length": 15,
        "max_grad_norm": 1.0,
        "loss_type": "mse",
    }
