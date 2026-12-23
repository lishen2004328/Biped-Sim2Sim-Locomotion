"""
03_rllib_ppo_compare：Unitree G1 MuJoCo Gymnasium 环境封装
将只读考场 src/envs/g1_mujoco_arena.py (UnitreeG1MuJoCoArena, obs_mode="student_122")
封装为标准 gymnasium.Env，供 Ray RLlib CPU-Worker 多进程并行采样与基准对比使用。
"""
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

# 确保多进程 Ray EnvRunner 子进程也能定位仓库根目录并导入只读考场
_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(os.path.dirname(_CUR_DIR))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.envs.g1_mujoco_arena import DEFAULT_G1_XML, UnitreeG1MuJoCoArena  # noqa: E402


class MujocoBipedGymEnv(gym.Env):
    """基于 UnitreeG1MuJoCoArena (student_122) 的标准 Gymnasium 封装。"""

    metadata = {"render_modes": []}

    def __init__(self, env_config: Optional[Dict[str, Any]] = None):
        super().__init__()
        cfg = dict(env_config or {})

        xml_path = str(cfg.get("xml_path") or DEFAULT_G1_XML)
        sim_dt = float(cfg.get("sim_dt", 0.0025))
        decimation = int(cfg.get("decimation", 8))
        gait_period = float(cfg.get("gait_period_sec", 0.8))

        self.max_episode_steps = int(cfg.get("max_episode_steps", 1000))
        self.action_clip = float(cfg.get("action_clip", 10.0))
        self.domain_randomization = bool(cfg.get("domain_randomization", True))

        self.friction_range = tuple(cfg.get("friction_range", (0.5, 1.25)))
        self.payload_mass_range = tuple(cfg.get("payload_mass_range", (-1.0, 2.0)))
        self.cmd_vel_x_range = tuple(cfg.get("cmd_vel_x_range", (0.2, 0.8)))
        self.cmd_vel_y_range = tuple(cfg.get("cmd_vel_y_range", (-0.2, 0.2)))
        self.cmd_yaw_range = tuple(cfg.get("cmd_yaw_range", (-0.4, 0.4)))
        self.default_cmd_vel = np.asarray(
            cfg.get("default_cmd_vel", [0.4, 0.0, 0.0]), dtype=np.float32
        )

        # 严格使用只读考场中的 student_122 零特权传感器观测模式
        self.arena = UnitreeG1MuJoCoArena(
            xml_path=xml_path,
            sim_dt=sim_dt,
            decimation=decimation,
            obs_mode="student_122",
            gait_period=gait_period,
        )

        # 122 维观测: ang_vel(3) + proj_grav(3) + cmd_vel(3) + q_rel(37) + dq(37) + last_act(37) + clock(2)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(122,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=-self.action_clip,
            high=self.action_clip,
            shape=(37,),
            dtype=np.float32,
        )

        self._step_idx = 0
        self._prev_action = np.zeros(37, dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        opts = dict(options or {})

        if self.domain_randomization:
            friction = float(
                opts.get(
                    "friction",
                    self.np_random.uniform(self.friction_range[0], self.friction_range[1]),
                )
            )
            payload_mass_kg = float(
                opts.get(
                    "payload_mass_kg",
                    self.np_random.uniform(self.payload_mass_range[0], self.payload_mass_range[1]),
                )
            )
            cmd_vel = opts.get("cmd_vel")
            if cmd_vel is None:
                cmd_vel = np.array(
                    [
                        self.np_random.uniform(self.cmd_vel_x_range[0], self.cmd_vel_x_range[1]),
                        self.np_random.uniform(self.cmd_vel_y_range[0], self.cmd_vel_y_range[1]),
                        self.np_random.uniform(self.cmd_yaw_range[0], self.cmd_yaw_range[1]),
                    ],
                    dtype=np.float32,
                )
            else:
                cmd_vel = np.asarray(cmd_vel, dtype=np.float32)
        else:
            friction = float(opts.get("friction", 1.0))
            payload_mass_kg = float(opts.get("payload_mass_kg", 0.0))
            cmd_vel = np.asarray(opts.get("cmd_vel", self.default_cmd_vel), dtype=np.float32)

        obs = self.arena.reset(
            friction=friction,
            payload_mass_kg=payload_mass_kg,
            cmd_vel=cmd_vel,
        )
        obs = np.nan_to_num(np.asarray(obs, dtype=np.float32), nan=0.0, posinf=10.0, neginf=-10.0)

        self._step_idx = 0
        self._prev_action.fill(0.0)

        info: Dict[str, Any] = {
            "friction": friction,
            "payload_mass_kg": payload_mass_kg,
            "cmd_vel": cmd_vel.tolist(),
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(
            np.asarray(action, dtype=np.float32).reshape(37),
            -self.action_clip,
            self.action_clip,
        )
        res = self.arena.step(act)

        obs = np.nan_to_num(
            np.asarray(res["obs"], dtype=np.float32), nan=0.0, posinf=10.0, neginf=-10.0
        )
        lin_vel = np.asarray(res["lin_vel"], dtype=np.float32)
        ang_vel = np.asarray(res["ang_vel"], dtype=np.float32)
        fallen = bool(res["fallen"])
        torque_diff = float(res["torque_diff"])

        # 速度跟踪、存活与平滑惩罚组合奖励（对齐双足运动控制物理语义）
        lin_err_sq = float(np.sum((lin_vel[:2] - self.arena.cmd_vel[:2]) ** 2))
        ang_err_sq = float((ang_vel[2] - self.arena.cmd_vel[2]) ** 2)
        r_track_lin = 1.5 * float(np.exp(-lin_err_sq / 0.25))
        r_track_ang = 0.75 * float(np.exp(-ang_err_sq / 0.25))
        r_alive = 0.0 if fallen else 0.5

        # 观测第 3~5 维为机身坐标系投影重力向量，理想直立为 [0, 0, -1]
        proj_grav = obs[3:6]
        p_orient = -1.0 * float(proj_grav[0] ** 2 + proj_grav[1] ** 2)
        p_act_rate = -0.005 * float(np.mean((act - self._prev_action) ** 2))
        p_torque_diff = -0.0002 * torque_diff
        p_fall = -10.0 if fallen else 0.0

        reward = float(
            r_track_lin + r_track_ang + r_alive + p_orient + p_act_rate + p_torque_diff + p_fall
        )

        self._prev_action = act.copy()
        self._step_idx += 1

        terminated = fallen
        truncated = bool((not terminated) and (self._step_idx >= self.max_episode_steps))

        info: Dict[str, Any] = {
            "step_count": self._step_idx,
            "pelvis_height": float(res["pelvis_height"]),
            "fallen": fallen,
            "torque_diff": torque_diff,
            "r_track_lin": r_track_lin,
            "r_track_ang": r_track_ang,
        }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        return None


def run_env_self_check(num_steps: int = 20) -> None:
    """运行独立 Gym 环境 20 步连通性与数值稳定性自检。"""
    env = MujocoBipedGymEnv({"domain_randomization": True})
    obs, info = env.reset(seed=42)
    assert obs.shape == (122,), f"观测维度错误: {obs.shape} != (122,)"
    assert obs.dtype == np.float32, f"观测类型错误: {obs.dtype}"
    assert np.all(np.isfinite(obs)), "初始观测包含 NaN/Inf"

    t0 = time.perf_counter()
    total_reward = 0.0
    for step_i in range(num_steps):
        action = np.zeros(37, dtype=np.float32)
        obs, reward, terminated, truncated, step_info = env.step(action)
        assert obs.shape == (122,), f"第 {step_i} 步观测维度异常: {obs.shape}"
        assert np.all(np.isfinite(obs)), f"第 {step_i} 步观测包含 NaN/Inf"
        assert isinstance(reward, float) and np.isfinite(reward), f"奖励异常: {reward}"
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        total_reward += reward
        if terminated or truncated:
            obs, _ = env.reset(seed=42 + step_i)

    elapsed = max(1e-6, time.perf_counter() - t0)
    fps = num_steps / elapsed
    env.close()
    print("=" * 76)
    print("[Gym 自检通过] MujocoBipedGymEnv (obs_mode=student_122)")
    print(f"               步数={num_steps} | obs_shape={obs.shape} | act_shape={env.action_space.shape}")
    print(f"               累计回报={total_reward:.3f} | 单环境 CPU 吞吐={fps:.1f} steps/s")
    print("=" * 76)


if __name__ == "__main__":
    run_env_self_check(20)
