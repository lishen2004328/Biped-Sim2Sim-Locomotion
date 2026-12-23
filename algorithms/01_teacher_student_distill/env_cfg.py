"""
01_teacher_student_distill 环境与两阶段训练配置
相比 00_baseline_biped_ppo 唯一核心改动：
1. 非对称观测分离：Student 仅用 122 维真实传感器 (IMU + 关节编码器 + 步态时钟，去除 base_lin_vel)；
   Teacher 额外接入 27 维特权物理信息 (base_lin_vel + 16点地形高程 + 足端接触力 + 地面摩擦/负载质量)。
2. 周期性步态参考相位奖励 (gait_phase_contact) + 强化力矩/加速度/动作变化率平滑惩罚。
3. 强域随机化 (摩擦 0.45~1.3, 躯干负载 -1~2.5 kg, 间隔随机水平推力)。
"""
import math
import torch

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab.envs.mdp as core_mdp
from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg


# ---------------------------------------------------------------------------
# 自定义观测与步态参考奖励函数
# ---------------------------------------------------------------------------

def gait_phase_obs(env, period: float = 0.8) -> torch.Tensor:
    """周期性步态相位时钟观测 [sin(2πφ), cos(2πφ)] (Student & Teacher 共享)。"""
    t = env.episode_length_buf.float() * float(env.step_dt)
    phase = (t % period) / period * (2.0 * math.pi)
    return torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)


def foot_contact_forces_obs(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Teacher 特权：左右足端三维接触力（按 ~350N 体重归一化）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]  # (N, 2, 3)
    return torch.clamp(forces.reshape(env.num_envs, -1) / 350.0, -3.0, 3.0)


def phys_params_obs(env, asset_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg) -> torch.Tensor:
    """Teacher 特权：地面/足端摩擦系数均值与躯干负载质量偏差（缓存以保持高仿真吞吐）。"""
    cache = getattr(env, "_biped_phys_cache", None)
    need_refresh = cache is None or cache.shape[0] != env.num_envs
    if not need_refresh and hasattr(env, "episode_length_buf"):
        # 新回合首步若发生质量/材料变化时做轻量刷新（每 200 步最多同步一次）
        if int(env.common_step_counter) % 200 == 0:
            need_refresh = True
    if need_refresh:
        asset = env.scene[asset_cfg.name]
        mats = asset.root_physx_view.get_material_properties()  # (N, S, 3) on CPU
        fric = mats[:, :, 0].mean(dim=-1, keepdim=True).to(env.device)
        masses = asset.root_physx_view.get_masses().to(env.device)  # (N, B)
        torso_mass = masses[:, body_cfg.body_ids].mean(dim=-1, keepdim=True)
        if not hasattr(env, "_base_torso_mass"):
            env._base_torso_mass = torso_mass.mean().detach()
        mass_delta = (torso_mass - env._base_torso_mass) / 5.0
        cache = torch.cat([fric, mass_delta], dim=-1)
        env._biped_phys_cache = cache
    return cache


def gait_phase_contact_reward(
    env,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    period: float = 0.8,
) -> torch.Tensor:
    """
    周期性步态参考相位奖励：
    - 移动指令 (|cmd| > 0.1) 时：引导左/右脚在对应半周期交替支撑与离地摆动；
    - 静止指令 (|cmd| <= 0.1) 时：鼓励双足平稳触地站立。
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    fz = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]  # (N, 2) -> [left, right]
    contact = (fz > 10.0).float()

    t = env.episode_length_buf.float() * float(env.step_dt)
    sin_p = torch.sin((t % period) / period * (2.0 * math.pi))

    cmd = env.command_manager.get_command(command_name)
    cmd_norm = torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])
    is_moving = (cmd_norm > 0.1).float()

    # 左支撑期 sin_p > 0.15, 右支撑期 sin_p < -0.15
    exp_left = (sin_p > -0.15).float()
    exp_right = (sin_p < 0.15).float()
    match_left = 1.0 - torch.abs(contact[:, 0] - exp_left)
    match_right = 1.0 - torch.abs(contact[:, 1] - exp_right)
    moving_rew = 0.5 * (match_left + match_right)
    stand_rew = 0.5 * (contact[:, 0] + contact[:, 1])
    return is_moving * moving_rew + (1.0 - is_moving) * stand_rew


# ---------------------------------------------------------------------------
# 非对称观测配置与 G1 环境定义
# ---------------------------------------------------------------------------

@configclass
class StudentSensorPolicyCfg(ObsGroup):
    """Student 真实传感器观测组（122 维：严格零特权、无 base_lin_vel）。"""

    base_ang_vel = ObsTerm(func=core_mdp.base_ang_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
    projected_gravity = ObsTerm(func=core_mdp.projected_gravity, noise=Unoise(n_min=-0.03, n_max=0.03))
    velocity_commands = ObsTerm(func=core_mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=core_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=core_mdp.joint_vel_rel, noise=Unoise(n_min=-0.35, n_max=0.35))
    actions = ObsTerm(func=core_mdp.last_action)
    gait_phase = ObsTerm(func=gait_phase_obs, params={"period": 0.8})

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class StudentHistorySensorCfg(StudentSensorPolicyCfg):
    """Student 4 帧历史传感器观测组（488 维：按 term-major 展平 4 步真实传感器窗口，破解 POMDP 盲区）。"""

    def __post_init__(self):
        super().__post_init__()
        self.history_length = 4
        self.flatten_history_dim = True


@configclass
class TeacherPrivilegedCfg(ObsGroup):
    """Teacher 独占特权观测组（27 维：真值线速度 + 16点地形高程 + 足端接触力 + 摩擦/负载）。"""

    base_lin_vel = ObsTerm(func=core_mdp.base_lin_vel)
    height_scan = ObsTerm(
        func=core_mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        clip=(-1.0, 1.0),
    )
    foot_contact_forces = ObsTerm(
        func=foot_contact_forces_obs,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
    )
    phys_params = ObsTerm(
        func=phys_params_obs,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "body_cfg": SceneEntityCfg("robot", body_names="torso_link"),
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class G1TeacherStudentEnvCfg(G1FlatEnvCfg):
    """带非对称特权观测、周期步态参考奖、平滑惩罚与强域随机化的 G1 环境配置。"""

    def __post_init__(self):
        super().__post_init__()

        # 启用轻量 16 点 (4x4) 地形高程雷达供 Teacher 使用
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.25, size=[0.75, 0.75]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )

        # 替换为非对称 Teacher单帧(122) + Privileged(27) 与 Student 4帧历史(488) 观测组
        self.observations.policy = StudentSensorPolicyCfg()
        self.observations.student_policy = StudentHistorySensorCfg()
        self.observations.privileged = TeacherPrivilegedCfg()

        # 强 Domain Randomization（冲量对齐盲测 40~120N × 0.12s ≈ 0.14~0.41 m/s，不逼出大扭矩畸形动作）
        self.events.physics_material.params["static_friction_range"] = (0.45, 1.30)
        self.events.physics_material.params["dynamic_friction_range"] = (0.40, 1.20)
        self.events.add_base_mass = EventTerm(
            func=core_mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "mass_distribution_params": (-1.0, 2.0),
                "operation": "add",
            },
        )
        self.events.push_robot = EventTerm(
            func=core_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(4.0, 7.0),
            params={"velocity_range": {"x": (-0.35, 0.35), "y": (-0.35, 0.35)}},
        )

        # 对齐 00 基线黄金稳态奖励配比 + 周期步态相位奖（避免过高力矩惩罚压垮起立探索）
        self.rewards.gait_phase_contact = RewTerm(
            func=gait_phase_contact_reward,
            weight=0.35,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
                "command_name": "base_velocity",
                "period": 0.8,
            },
        )
        self.rewards.action_rate_l2.weight = -0.006
        self.rewards.dof_acc_l2.weight = -1.2e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*", "torso_joint"]
        )
        self.rewards.dof_torques_l2.weight = -2.5e-6
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"]
        )


# ---------------------------------------------------------------------------
# Phase 1 (Teacher PPO) 与 Phase 2 (Student Distillation) 配置
# ---------------------------------------------------------------------------

@configclass
class G1TeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 500
    save_interval = 50
    experiment_name = "01_teacher_student_distill"
    obs_groups = {
        "policy": ["policy", "privileged"],
        "critic": ["policy", "privileged"],
    }
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128, 128],
        critic_hidden_dims=[256, 128, 128],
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
class G1StudentDistillRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 250
    save_interval = 50
    experiment_name = "01_teacher_student_distill"
    obs_groups = {
        "policy": ["student_policy"],
        "teacher": ["policy", "privileged"],
    }
    policy = RslRlDistillationStudentTeacherCfg(
        init_noise_std=0.1,
        noise_std_type="scalar",
        student_obs_normalization=False,
        teacher_obs_normalization=False,
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[256, 128, 128],
        activation="elu",
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=6,
        learning_rate=1.0e-3,
        gradient_length=15,
        max_grad_norm=1.0,
        optimizer="adam",
        loss_type="mse",
    )
