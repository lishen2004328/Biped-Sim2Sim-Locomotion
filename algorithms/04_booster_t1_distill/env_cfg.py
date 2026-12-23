"""
04_booster_t1_distill 环境与两阶段特权蒸馏训练配置（Booster T1 12-DoF）
相比基线核心改动：
1. 接入 BoosterRobotics/booster_gym 官方 Booster T1 12-DoF URDF 资产 (UrdfFileCfg)，
   显式锁定 12 维下肢关节顺序 (preserve_order=True) 与 MuJoCo 考场 100% 对齐。
2. 非对称观测分离：Student 仅用 47 维真实传感器 (IMU + 12关节编码器 + 上一动作 + 2维步态时钟，去除 base_lin_vel)；
   Teacher 额外接入 27 维特权物理信息 (base_lin_vel + 16点地形高程 + 双足接触力 + 摩擦/负载质量)。
3. 周期性步态参考相位奖励 (gait_phase_contact) + 力矩/加速度/动作变化率平滑惩罚 + 强域随机化 (DR)。
"""
import math
import os
import torch

import isaaclab.envs.mdp as core_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vel_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

# 定位工作区根目录与官方 Booster T1 URDF 资产路径
ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
T1_URDF_PATH = os.path.join(ROOT_DIR, "src", "assets", "booster_t1", "T1_locomotion.urdf")

# Booster T1 12-DoF 运动关节显式顺序（与 src/envs/t1_mujoco_arena.py 严格一致）
T1_12_JOINTS = [
    "Left_Hip_Pitch",
    "Left_Hip_Roll",
    "Left_Hip_Yaw",
    "Left_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Hip_Pitch",
    "Right_Hip_Roll",
    "Right_Hip_Yaw",
    "Right_Knee_Pitch",
    "Right_Ankle_Pitch",
    "Right_Ankle_Roll",
]


# ---------------------------------------------------------------------------
# Booster T1 机器人资产配置 (UrdfFileCfg -> PhysX Articulation)
# ---------------------------------------------------------------------------

BOOSTER_T1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=T1_URDF_PATH,
        fix_base=False,
        merge_fixed_joints=True,
        make_instanceable=True,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.70),
        joint_pos={
            ".*_Hip_Pitch": -0.20,
            ".*_Knee_Pitch": 0.40,
            ".*_Ankle_Pitch": -0.25,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_Hip_Pitch", ".*_Hip_Roll", ".*_Hip_Yaw", ".*_Knee_Pitch"],
            effort_limit_sim={
                ".*_Hip_Pitch": 45.0,
                ".*_Hip_Roll": 45.0,
                ".*_Hip_Yaw": 30.0,
                ".*_Knee_Pitch": 65.0,
            },
            stiffness=200.0,
            damping=5.0,
            armature=0.01,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_Ankle_Pitch", ".*_Ankle_Roll"],
            effort_limit_sim={
                ".*_Ankle_Pitch": 24.0,
                ".*_Ankle_Roll": 15.0,
            },
            stiffness=50.0,
            damping=1.0,
            armature=0.01,
        ),
    },
)


# ---------------------------------------------------------------------------
# 自定义观测与步态参考奖励函数
# ---------------------------------------------------------------------------

def gait_phase_obs(env, period: float = 0.8) -> torch.Tensor:
    """周期性步态相位时钟观测 [sin(2πφ), cos(2πφ)] (Student & Teacher 共享)。"""
    t = env.episode_length_buf.float() * float(env.step_dt)
    phase = (t % period) / period * (2.0 * math.pi)
    return torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)


def foot_contact_forces_obs(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Teacher 特权：左右足端三维接触力（按 T1 ~310N 体重归一化）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]  # (N, 2, 3)
    return torch.clamp(forces.reshape(env.num_envs, -1) / 310.0, -3.0, 3.0)


def phys_params_obs(env, asset_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg) -> torch.Tensor:
    """Teacher 特权：足端/连杆摩擦系数均值与 Trunk 负载质量偏差（缓存以保持高仿真吞吐）。"""
    cache = getattr(env, "_t1_phys_cache", None)
    need_refresh = cache is None or cache.shape[0] != env.num_envs
    if not need_refresh and hasattr(env, "episode_length_buf"):
        # 每 200 步轻量同步一次，避免每步跨设备读取 PhysX 视图开销
        if int(env.common_step_counter) % 200 == 0:
            need_refresh = True
    if need_refresh:
        asset = env.scene[asset_cfg.name]
        mats = asset.root_physx_view.get_material_properties()
        fric = mats[:, :, 0].mean(dim=-1, keepdim=True).to(env.device)
        masses = asset.root_physx_view.get_masses().to(env.device)
        trunk_mass = masses[:, body_cfg.body_ids].mean(dim=-1, keepdim=True)
        if not hasattr(env, "_base_trunk_mass"):
            env._base_trunk_mass = trunk_mass.mean().detach()
        mass_delta = (trunk_mass - env._base_trunk_mass) / 5.0
        cache = torch.cat([fric, mass_delta], dim=-1)
        env._t1_phys_cache = cache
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

    exp_left = (sin_p >= -0.05).float()
    exp_right = (sin_p <= 0.05).float()
    match_left = 1.0 - torch.abs(contact[:, 0] - exp_left)
    match_right = 1.0 - torch.abs(contact[:, 1] - exp_right)
    # 引入乘积协同项：只有双脚同时遵循互补相位才获满分，抑制同频蹦跳作弊
    moving_rew = 0.5 * (match_left + match_right) + 0.5 * (match_left * match_right)
    stand_rew = 0.5 * (contact[:, 0] + contact[:, 1])
    return is_moving * moving_rew + (1.0 - is_moving) * stand_rew


def both_feet_air_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """严惩双足同时离地腾空（彻底根除并腿蹦跳步态）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    fz = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]  # (N, 2)
    both_air = ((fz[:, 0] <= 10.0) & (fz[:, 1] <= 10.0)).float()
    return both_air


def gait_joint_target_reward(
    env,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    period: float = 0.6,
) -> torch.Tensor:
    """
    左右镜像自然步态轨迹引导奖励（asset_cfg 顺序：[L_Hip_Pitch, L_Knee, R_Hip_Pitch, R_Knee]）：
    引导摆动腿充分前摆并优雅屈膝抬腿，支撑腿柔和微屈后蹬，彻底消除“高低脚”不对称与直腿僵尸步。
    """
    robot = env.scene[asset_cfg.name]
    q_rel = robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]

    t = env.episode_length_buf.float() * float(env.step_dt)
    sin_p = torch.sin((t % period) / period * (2.0 * math.pi))

    cmd = env.command_manager.get_command(command_name)
    is_moving = ((torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])) > 0.1).float()
    v_scale = torch.clamp(torch.abs(cmd[:, 0]) / 0.65, 0.25, 1.20) * is_moving

    stance_l = torch.clamp(sin_p, 0.0, 1.0)
    swing_l = torch.clamp(-sin_p, 0.0, 1.0)
    stance_r = swing_l
    swing_r = stance_l

    hip_ref_l = (-0.26 * swing_l + 0.12 * stance_l) * v_scale
    hip_ref_r = (-0.26 * swing_r + 0.12 * stance_r) * v_scale
    knee_ref_l = 0.34 * swing_l * v_scale
    knee_ref_r = 0.34 * swing_r * v_scale

    err_sq = (
        (q_rel[:, 0] - hip_ref_l) ** 2
        + (q_rel[:, 2] - hip_ref_r) ** 2
        + 0.8 * ((q_rel[:, 1] - knee_ref_l) ** 2 + (q_rel[:, 3] - knee_ref_r) ** 2)
    )
    return torch.exp(-4.0 * err_sq)


# ---------------------------------------------------------------------------
# Booster T1 专属动作、观测、奖励与终止条件配置
# ---------------------------------------------------------------------------

@configclass
class T1ActionsCfg:
    """Booster T1 12-DoF 关节位置动作（显式锁定关节顺序）。"""

    joint_pos = core_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=T1_12_JOINTS,
        scale=0.25,
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class StudentSensorPolicyCfg(ObsGroup):
    """Student 真实传感器观测组（47 维：严格零特权、无 base_lin_vel）。"""

    base_ang_vel = ObsTerm(func=core_mdp.base_ang_vel, noise=Unoise(n_min=-0.10, n_max=0.10))
    projected_gravity = ObsTerm(func=core_mdp.projected_gravity, noise=Unoise(n_min=-0.03, n_max=0.03))
    velocity_commands = ObsTerm(func=core_mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(
        func=core_mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=T1_12_JOINTS, preserve_order=True)},
        noise=Unoise(n_min=-0.01, n_max=0.01),
    )
    joint_vel = ObsTerm(
        func=core_mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=T1_12_JOINTS, preserve_order=True)},
        noise=Unoise(n_min=-0.35, n_max=0.35),
    )
    actions = ObsTerm(func=core_mdp.last_action)
    gait_phase = ObsTerm(func=gait_phase_obs, params={"period": 0.6})

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class StudentHistorySensorCfg(StudentSensorPolicyCfg):
    """Student 4 帧降噪历史传感器观测组（188 维：term-major 展平 4 步真实传感器窗口）。"""

    def __post_init__(self):
        super().__post_init__()
        self.history_length = 4
        self.flatten_history_dim = True


@configclass
class TeacherPrivilegedCfg(ObsGroup):
    """Teacher 独占特权观测组（27 维：真值线速度 + 16点地形高程 + 双足接触力 + 摩擦/负载）。"""

    base_lin_vel = ObsTerm(func=core_mdp.base_lin_vel)
    height_scan = ObsTerm(
        func=core_mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        clip=(-1.0, 1.0),
    )
    foot_contact_forces = ObsTerm(
        func=foot_contact_forces_obs,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_foot_link", "right_foot_link"], preserve_order=True
            )
        },
    )
    phys_params = ObsTerm(
        func=phys_params_obs,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "body_cfg": SceneEntityCfg("robot", body_names="Trunk"),
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class T1ObservationsCfg:
    """非对称 Teacher-Student 观测配置。"""

    policy: StudentSensorPolicyCfg = StudentSensorPolicyCfg()
    student_policy: StudentHistorySensorCfg = StudentHistorySensorCfg()
    privileged: TeacherPrivilegedCfg = TeacherPrivilegedCfg()


@configclass
class T1RewardsCfg:
    """Booster T1 强追速大步态、低抖振周期步态奖励配置（根治原地碎步站桩）。"""

    termination_penalty = RewTerm(func=core_mdp.is_terminated, weight=-100.0)
    track_lin_vel_xy_exp = RewTerm(
        func=vel_mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=3.5,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    track_ang_vel_z_exp = RewTerm(
        func=vel_mdp.track_ang_vel_z_world_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    lin_vel_z_l2 = RewTerm(func=core_mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=core_mdp.ang_vel_xy_l2, weight=-0.35)
    flat_orientation_l2 = RewTerm(func=core_mdp.flat_orientation_l2, weight=-5.0)
    both_feet_air = RewTerm(
        func=both_feet_air_penalty,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_foot_link", "right_foot_link"], preserve_order=True
            ),
        },
    )
    feet_air_time = RewTerm(
        func=vel_mdp.feet_air_time_positive_biped,
        weight=0.8,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
            "threshold": 0.20,
        },
    )
    feet_slide = RewTerm(
        func=vel_mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot_link"),
        },
    )
    gait_phase_contact = RewTerm(
        func=gait_phase_contact_reward,
        weight=1.2,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_foot_link", "right_foot_link"], preserve_order=True
            ),
            "command_name": "base_velocity",
            "period": 0.6,
        },
    )
    gait_joint_target = RewTerm(
        func=gait_joint_target_reward,
        weight=0.8,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["Left_Hip_Pitch", "Left_Knee_Pitch", "Right_Hip_Pitch", "Right_Knee_Pitch"],
                preserve_order=True,
            ),
            "command_name": "base_velocity",
            "period": 0.6,
        },
    )
    dof_pos_limits = RewTerm(
        func=core_mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_Ankle_Pitch", ".*_Ankle_Roll"])},
    )
    joint_deviation_hip = RewTerm(
        func=core_mdp.joint_deviation_l1,
        weight=-0.60,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_Hip_Yaw", ".*_Hip_Roll"])},
    )
    joint_deviation_ankle = RewTerm(
        func=core_mdp.joint_deviation_l1,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_Ankle_Pitch", ".*_Ankle_Roll"])},
    )
    action_rate_l2 = RewTerm(func=core_mdp.action_rate_l2, weight=-0.02)
    dof_acc_l2 = RewTerm(
        func=core_mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=T1_12_JOINTS)},
    )
    dof_torques_l2 = RewTerm(
        func=core_mdp.joint_torques_l2,
        weight=-2.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=T1_12_JOINTS)},
    )


@configclass
class T1TerminationsCfg:
    """Booster T1 终止条件配置（超时 + Trunk 触地 + 躯干跌落高度阈值）。"""

    time_out = DoneTerm(func=core_mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=core_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="Trunk"), "threshold": 1.0},
    )
    base_height = DoneTerm(
        func=core_mdp.root_height_below_minimum,
        params={"minimum_height": 0.42},
    )


@configclass
class T1TeacherStudentEnvCfg(LocomotionVelocityRoughEnvCfg):
    """带非对称特权观测、周期步态参考奖、平滑惩罚与强域随机化的 Booster T1 环境配置。"""

    actions: T1ActionsCfg = T1ActionsCfg()
    observations: T1ObservationsCfg = T1ObservationsCfg()
    rewards: T1RewardsCfg = T1RewardsCfg()
    terminations: T1TerminationsCfg = T1TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # 替换机器人资产为 Booster T1 URDF，并切换平坦考场 + 4x4 地形高程雷达
        self.scene.robot = BOOSTER_T1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None

        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Trunk",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.25, size=[0.75, 0.75]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # 速度指令范围（强制以行进为主，避免用零速站桩刷分）
        self.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.25, 0.25)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.6, 0.6)

        # 强 Domain Randomization（对齐 100-Trials 抗扰盲测域，并将躯干名绑定为 Trunk）
        self.events.physics_material.params["static_friction_range"] = (0.45, 1.30)
        self.events.physics_material.params["dynamic_friction_range"] = (0.40, 1.20)
        self.events.add_base_mass = EventTerm(
            func=core_mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="Trunk"),
                "mass_distribution_params": (-1.0, 2.5),
                "operation": "add",
            },
        )
        self.events.base_com = EventTerm(
            func=core_mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="Trunk"),
                "com_range": {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "z": (-0.02, 0.02)},
            },
        )
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ["Trunk"]
        self.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        self.events.push_robot = EventTerm(
            func=core_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 8.0),
            params={"velocity_range": {"x": (-0.55, 0.55), "y": (-0.55, 0.55)}},
        )


# ---------------------------------------------------------------------------
# Phase 1 (Teacher PPO) 与 Phase 2 (Student Distillation) 配置
# ---------------------------------------------------------------------------

@configclass
class T1TeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 500
    save_interval = 50
    experiment_name = "04_booster_t1_distill"
    obs_groups = {
        "policy": ["policy", "privileged"],
        "critic": ["policy", "privileged"],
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
class T1StudentDistillRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 250
    save_interval = 50
    experiment_name = "04_booster_t1_distill"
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
        teacher_hidden_dims=[512, 256, 128],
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