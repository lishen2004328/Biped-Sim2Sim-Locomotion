"""
05_g1_12dof_aligned_distill 环境与两阶段特权蒸馏配置（Unitree G1 同源 12-DoF）
相比 01_teacher_student_distill 唯一核心改动：
1. 资产同源对齐：采用官方 g1_12dof.urdf (UrdfFileCfg) 与 MuJoCo 考场 g1_12dof.xml 成对对齐，
   锁定 12 关节顺序 (preserve_order=True)、真实力矩上限 (88/139/50 Nm)、PD 增益与 action_scale=0.25。
2. 47 维零特权 Student (去 base_lin_vel + 2 维步态时钟) <- 74 维 Teacher (含地形高程+足底接触力+摩擦负载)。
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

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
G1_12_URDF_PATH = os.path.join(ROOT_DIR, "src", "assets", "unitree_g1", "g1_12dof.urdf")

G1_12_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

UNITREE_G1_12DOF_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=G1_12_URDF_PATH,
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
        pos=(0.0, 0.0, 0.785),
        joint_pos={
            ".*_hip_pitch_joint": -0.10,
            ".*_knee_joint": 0.30,
            ".*_ankle_pitch_joint": -0.20,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_hip_yaw_joint", ".*_knee_joint"],
            effort_limit_sim={
                ".*_hip_pitch_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_yaw_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            stiffness={
                ".*_hip_pitch_joint": 150.0,
                ".*_hip_roll_joint": 150.0,
                ".*_hip_yaw_joint": 150.0,
                ".*_knee_joint": 200.0,
            },
            damping={
                ".*_hip_pitch_joint": 4.0,
                ".*_hip_roll_joint": 4.0,
                ".*_hip_yaw_joint": 4.0,
                ".*_knee_joint": 5.0,
            },
            armature=0.01,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=50.0,
            stiffness=40.0,
            damping=2.0,
            armature=0.01,
        ),
    },
)


def gait_phase_obs(env, period: float = 0.8) -> torch.Tensor:
    """周期性步态相位时钟观测 [sin(2πφ), cos(2πφ)]。"""
    t = env.episode_length_buf.float() * float(env.step_dt)
    phase = (t % period) / period * (2.0 * math.pi)
    return torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)


def foot_contact_forces_obs(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Teacher 特权：左右足端三维接触力（按 ~350N 体重归一化）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return torch.clamp(forces.reshape(env.num_envs, -1) / 350.0, -3.0, 3.0)


def phys_params_obs(env, asset_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg) -> torch.Tensor:
    """Teacher 特权：摩擦系数与 pelvis 负载质量偏差（缓存以保证吞吐）。"""
    cache = getattr(env, "_g1_12_phys_cache", None)
    need_refresh = cache is None or cache.shape[0] != env.num_envs
    if not need_refresh and hasattr(env, "episode_length_buf") and int(env.common_step_counter) % 200 == 0:
        need_refresh = True
    if need_refresh:
        asset = env.scene[asset_cfg.name]
        mats = asset.root_physx_view.get_material_properties()
        fric = mats[:, :, 0].mean(dim=-1, keepdim=True).to(env.device)
        masses = asset.root_physx_view.get_masses().to(env.device)
        pelvis_mass = masses[:, body_cfg.body_ids].mean(dim=-1, keepdim=True)
        if not hasattr(env, "_base_pelvis_mass"):
            env._base_pelvis_mass = pelvis_mass.mean().detach()
        mass_delta = (pelvis_mass - env._base_pelvis_mass) / 5.0
        cache = torch.cat([fric, mass_delta], dim=-1)
        env._g1_12_phys_cache = cache
    return cache


def gait_phase_contact_reward(
    env,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    period: float = 0.8,
) -> torch.Tensor:
    """周期性步态参考相位奖励。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    fz = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    contact = (fz > 10.0).float()
    t = env.episode_length_buf.float() * float(env.step_dt)
    sin_p = torch.sin((t % period) / period * (2.0 * math.pi))

    cmd = env.command_manager.get_command(command_name)
    is_moving = ((torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])) > 0.1).float()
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
    fz = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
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


@configclass
class G112ActionsCfg:
    joint_pos = core_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=G1_12_JOINTS,
        scale=0.25,
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class StudentSensorPolicyCfg(ObsGroup):
    """Student 47 维真实传感器观测（严格零特权、无 base_lin_vel）。"""

    base_ang_vel = ObsTerm(func=core_mdp.base_ang_vel, noise=Unoise(n_min=-0.10, n_max=0.10))
    projected_gravity = ObsTerm(func=core_mdp.projected_gravity, noise=Unoise(n_min=-0.03, n_max=0.03))
    velocity_commands = ObsTerm(func=core_mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(
        func=core_mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_12_JOINTS, preserve_order=True)},
        noise=Unoise(n_min=-0.01, n_max=0.01),
    )
    joint_vel = ObsTerm(
        func=core_mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_12_JOINTS, preserve_order=True)},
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
    """Teacher 27 维特权物理观测。"""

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
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            )
        },
    )
    phys_params = ObsTerm(
        func=phys_params_obs,
        params={"asset_cfg": SceneEntityCfg("robot"), "body_cfg": SceneEntityCfg("robot", body_names="pelvis")},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class G112ObservationsCfg:
    policy: StudentSensorPolicyCfg = StudentSensorPolicyCfg()
    student_policy: StudentHistorySensorCfg = StudentHistorySensorCfg()
    privileged: TeacherPrivilegedCfg = TeacherPrivilegedCfg()


@configclass
class G112RewardsCfg:
    termination_penalty = RewTerm(func=core_mdp.is_terminated, weight=-100.0)
    track_lin_vel_xy_exp = RewTerm(
        func=vel_mdp.track_lin_vel_xy_yaw_frame_exp, weight=3.5, params={"command_name": "base_velocity", "std": 0.25}
    )
    track_ang_vel_z_exp = RewTerm(
        func=vel_mdp.track_ang_vel_z_world_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.25}
    )
    lin_vel_z_l2 = RewTerm(func=core_mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=core_mdp.ang_vel_xy_l2, weight=-0.35)
    flat_orientation_l2 = RewTerm(func=core_mdp.flat_orientation_l2, weight=-5.0)
    both_feet_air = RewTerm(
        func=both_feet_air_penalty,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
        },
    )
    feet_air_time = RewTerm(
        func=vel_mdp.feet_air_time_positive_biped,
        weight=0.8,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "threshold": 0.20,
        },
    )
    feet_slide = RewTerm(
        func=vel_mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    gait_phase_contact = RewTerm(
        func=gait_phase_contact_reward,
        weight=1.2,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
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
                joint_names=["left_hip_pitch_joint", "left_knee_joint", "right_hip_pitch_joint", "right_knee_joint"],
                preserve_order=True,
            ),
            "command_name": "base_velocity",
            "period": 0.6,
        },
    )
    dof_pos_limits = RewTerm(
        func=core_mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    joint_deviation_hip = RewTerm(
        func=core_mdp.joint_deviation_l1,
        weight=-0.60,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    joint_deviation_ankle = RewTerm(
        func=core_mdp.joint_deviation_l1,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    action_rate_l2 = RewTerm(func=core_mdp.action_rate_l2, weight=-0.015)
    dof_acc_l2 = RewTerm(
        func=core_mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_12_JOINTS)},
    )
    dof_torques_l2 = RewTerm(
        func=core_mdp.joint_torques_l2,
        weight=-2.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_12_JOINTS)},
    )


@configclass
class G112TerminationsCfg:
    time_out = DoneTerm(func=core_mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=core_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="pelvis"), "threshold": 1.0},
    )
    base_height = DoneTerm(
        func=core_mdp.root_height_below_minimum,
        params={"minimum_height": 0.45},
    )


@configclass
class G112TeacherStudentEnvCfg(LocomotionVelocityRoughEnvCfg):
    """同源 Unitree G1 12-DoF 非对称特权蒸馏环境。"""

    actions: G112ActionsCfg = G112ActionsCfg()
    observations: G112ObservationsCfg = G112ObservationsCfg()
    rewards: G112RewardsCfg = G112RewardsCfg()
    terminations: G112TerminationsCfg = G112TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_G1_12DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None

        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/pelvis",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.25, size=[0.75, 0.75]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        self.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.25, 0.25)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.6, 0.6)

        self.events.physics_material.params["static_friction_range"] = (0.45, 1.30)
        self.events.physics_material.params["dynamic_friction_range"] = (0.40, 1.20)
        self.events.add_base_mass = EventTerm(
            func=core_mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
                "mass_distribution_params": (-1.0, 2.5),
                "operation": "add",
            },
        )
        self.events.base_com = EventTerm(
            func=core_mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
                "com_range": {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "z": (-0.02, 0.02)},
            },
        )
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ["pelvis"]
        self.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        }
        self.events.push_robot = EventTerm(
            func=core_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 8.0),
            params={"velocity_range": {"x": (-0.50, 0.50), "y": (-0.50, 0.50)}},
        )


@configclass
class G112TeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 500
    save_interval = 50
    experiment_name = "05_g1_12dof_aligned_distill"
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
class G112StudentDistillRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 250
    save_interval = 50
    experiment_name = "05_g1_12dof_aligned_distill"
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
