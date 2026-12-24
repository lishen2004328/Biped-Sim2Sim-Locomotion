"""
10_parkour_sym_v2 环境与对称版 PPO 配置（Unitree G1 12-DoF）
相对 08_extreme_terrain_parkour 的 4 项治本改动：
  1. 左右镜像对称增强 + Mirror Loss (rsl_rl 原生 symmetry_cfg, coeff=1.0)；
  2. 直桥悬崖上下楼梯地形（6 上 + 顶台 + 6 下 + 两侧深坑 -0.35m，课程收窄桥宽 3.2m->1.8m）；
  3. 放宽偏航角速度指令范围至 ang_vel_z ∈ [-0.80, +0.80] rad/s（原 08 锁死 ±0.25）；
  4. 收紧偏航跟踪奖励：exp(weight=3.5, std=0.15) + 全局 L2(weight=-0.50)。
部署观测保持 100% 兼容 212D（188D 本体历史 + 24D D435i），训完直插 09 舱。
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import trimesh

import isaaclab.envs.mdp as core_mdp
import isaaclab.terrains as terrain_gen
from isaaclab.managers import (
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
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


_ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
_ALGO08_DIR = os.path.abspath(os.path.join(_ALGO_DIR, "..", "08_extreme_terrain_parkour"))
if _ALGO_DIR not in sys.path:
    sys.path.insert(0, _ALGO_DIR)

_MOD08 = _load_mod("_biped_algo08_env_cfg", os.path.join(_ALGO08_DIR, "env_cfg.py"))
G1ExtremeParkourEnvCfg = _MOD08.G1ExtremeParkourEnvCfg
ang_vel_z_tracking_l2 = _MOD08.ang_vel_z_tracking_l2
feet_stumble_penalty = _MOD08.feet_stumble_penalty
rel_base_height_below_min = _MOD08.rel_base_height_below_min


def _box_mesh(cx: float, cy: float, top_z: float, sx: float, sy: float, base_z: float = -0.35) -> trimesh.Trimesh:
    h = max(0.02, float(top_z - base_z))
    cz = float(base_z) + 0.5 * h
    return trimesh.creation.box(
        extents=(float(sx), float(sy), h),
        transform=trimesh.transformations.translation_matrix([float(cx), float(cy), cz]),
    )


def straight_bridge_stairs_terrain(
    difficulty: float,
    cfg: "StraightBridgeStairsTerrainCfg",
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """
    生成带两侧悬崖的直桥上下楼梯（严格沿 +X 前进）：
      [起步平地] -> [6 级上行] -> [顶台] -> [6 级下行] -> [终点平地]
    随 curriculum difficulty (0->1)：
      - 台阶高度从 step_height_range[0] 升至 step_height_range[1]
      - 桥面宽度从 bridge_width_range[1] 收窄至 bridge_width_range[0]
    """
    sx_tot, sy_tot = float(cfg.size[0]), float(cfg.size[1])
    cy = 0.5 * sy_tot
    base_z = float(cfg.cliff_depth)

    step_h = float(cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0]))
    bridge_w = float(cfg.bridge_width_range[1] - difficulty * (cfg.bridge_width_range[1] - cfg.bridge_width_range[0]))
    step_w = float(cfg.step_width)
    num_steps = int(cfg.num_steps)
    top_plat_len = float(cfg.top_platform_len)

    # 底层悬崖深坑底板（跌落即触发相对高度终止，强化中线保持意识）
    meshes: list[trimesh.Trimesh] = [
        _box_mesh(0.5 * sx_tot, cy, base_z, sx_tot, sy_tot, base_z=base_z - 0.10),
    ]

    stairs_span = 2 * num_steps * step_w + top_plat_len
    cfg_start_len = float(getattr(cfg, "start_len", 0.0))
    start_len = cfg_start_len if cfg_start_len > 0.0 else max(2.2, 0.5 * (sx_tot - stairs_span))
    x_cur = 0.0

    # 1. 起步平地
    meshes.append(_box_mesh(x_cur + 0.5 * start_len, cy, 0.0, start_len, bridge_w, base_z=base_z))
    spawn_gap = float(getattr(cfg, "spawn_to_stairs_dist", 0.0))
    origin_x = max(0.45, start_len - spawn_gap) if spawn_gap > 0.0 else min(1.0, 0.45 * start_len)
    origin = np.array([origin_x, cy, 0.0], dtype=np.float64)
    x_cur += start_len

    # 2. 6 级上行楼梯
    for i in range(1, num_steps + 1):
        meshes.append(_box_mesh(x_cur + 0.5 * step_w, cy, i * step_h, step_w, bridge_w, base_z=base_z))
        x_cur += step_w

    # 3. 顶台
    top_z = num_steps * step_h
    meshes.append(_box_mesh(x_cur + 0.5 * top_plat_len, cy, top_z, top_plat_len, bridge_w, base_z=base_z))
    x_cur += top_plat_len

    # 4. 6 级下行楼梯
    for i in range(1, num_steps + 1):
        d_top = max(0.0, (num_steps - i) * step_h)
        meshes.append(_box_mesh(x_cur + 0.5 * step_w, cy, d_top, step_w, bridge_w, base_z=base_z))
        x_cur += step_w

    # 5. 终点平地
    end_len = max(1.8, sx_tot - x_cur)
    meshes.append(_box_mesh(x_cur + 0.5 * end_len, cy, 0.0, end_len, bridge_w, base_z=base_z))

    return meshes, origin


@configclass
class StraightBridgeStairsTerrainCfg(SubTerrainBaseCfg):
    """直桥悬崖上下楼梯子地形配置。"""

    function = straight_bridge_stairs_terrain
    num_steps: int = 6
    step_width: float = 0.32
    step_height_range: tuple[float, float] = (0.06, 0.14)
    bridge_width_range: tuple[float, float] = (1.80, 3.20)
    top_platform_len: float = 1.20
    cliff_depth: float = -0.35
    start_len: float = 0.0
    spawn_to_stairs_dist: float = 0.0


SYM_V2_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(10.5, 6.0),
    border_width=15.0,
    num_rows=8,
    num_cols=8,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "straight_bridge_stairs": StraightBridgeStairsTerrainCfg(
            proportion=0.75,
            num_steps=6,
            step_width=0.32,
            step_height_range=(0.06, 0.14),
            bridge_width_range=(1.80, 3.20),
            top_platform_len=1.20,
            cliff_depth=-0.35,
        ),
        "flat_antipush": terrain_gen.MeshPlaneTerrainCfg(
            proportion=0.25,
        ),
    },
)


@configclass
class G1ParkourSymV2EnvCfg(G1ExtremeParkourEnvCfg):
    """10_parkour_sym_v2 对称版直桥楼梯环境（兼容 212D 部署观测）。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = SYM_V2_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 2

        # 出生直面楼梯并注入 ±20° 偏姿，强化带偏主动回正能力
        if hasattr(self.events, "reset_base") and isinstance(self.events.reset_base.params, dict):
            self.events.reset_base.params["pose_range"] = {
                "x": (-0.25, 0.25),
                "y": (-0.25, 0.25),
                "z": (0.01, 0.02),
                "yaw": (-0.35, 0.35),
            }

        # 放宽偏航角速度指令至 [-0.80, +0.80] rad/s（原 08 锁死 ±0.25）
        self.commands.base_velocity.ranges.lin_vel_x = (0.35, 0.90)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.20, 0.20)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.80, 0.80)

        # 收紧偏航跟踪奖励，彻底治本左转失聪与右偏画弧
        self.rewards.track_lin_vel_xy_exp.weight = 4.0
        self.rewards.track_ang_vel_z_exp.weight = 3.5
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.15
        self.rewards.ang_vel_z_err_l2 = RewTerm(
            func=ang_vel_z_tracking_l2,
            weight=-0.50,
            params={"command_name": "base_velocity"},
        )
        self.rewards.feet_stumble.weight = -1.5

        self.terminations.base_height = DoneTerm(
            func=rel_base_height_below_min,
            params={"minimum_rel_height": 0.36},
        )
        self.terminations.bad_orientation = DoneTerm(
            func=core_mdp.bad_orientation,
            params={"limit_angle": 1.05},
        )


@configclass
class G1ParkourSymV21PolishEnvCfg(G1ParkourSymV2EnvCfg):
    """10_parkour_sym_v2.1 精修环境：100% 纯直桥高阶 (0.08~0.14m) + 短起步距 1.0m。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = SYM_V21_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 3
        if hasattr(self.events, "reset_base") and isinstance(self.events.reset_base.params, dict):
            self.events.reset_base.params["pose_range"] = {
                "x": (-0.15, 0.15),
                "y": (-0.25, 0.25),
                "z": (0.01, 0.02),
                "yaw": (-0.30, 0.30),
            }


SYM_V21_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(9.6, 6.0),
    border_width=15.0,
    num_rows=8,
    num_cols=8,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "straight_bridge_stairs": StraightBridgeStairsTerrainCfg(
            proportion=1.0,
            num_steps=6,
            step_width=0.32,
            step_height_range=(0.08, 0.14),
            bridge_width_range=(1.80, 3.00),
            top_platform_len=1.20,
            cliff_depth=-0.35,
            start_len=1.60,
            spawn_to_stairs_dist=1.00,
        ),
    },
)


@configclass
class G1ParkourSymV2PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """单阶段端到端非对称 PPO + rsl_rl 原生左右镜像增强与 Mirror Loss。"""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "10_parkour_sym_v2"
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
