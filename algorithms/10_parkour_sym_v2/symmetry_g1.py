"""
Unitree G1 12-DoF 观测与动作左右镜像对称算子（对齐 rsl_rl PPO symmetry_cfg）。

精确维度布局（严格对应 05/08/10 的 env_cfg.py）：
  - student_policy (188D, term-major, history_length=4):
      [0:12]    base_ang_vel        (4×3D)  -> (-wx, +wy, -wz)
      [12:24]   projected_gravity   (4×3D)  -> (+gx, -gy, +gz)
      [24:36]   velocity_commands   (4×3D)  -> (+vx, -vy, -wz)
      [36:84]   joint_pos_rel       (4×12D) -> swap(L,R) * [+1, -1, -1, +1, +1, -1]
      [84:132]  joint_vel_rel       (4×12D) -> swap(L,R) * [+1, -1, -1, +1, +1, -1]
      [132:180] last_action         (4×12D) -> swap(L,R) * [+1, -1, -1, +1, +1, -1]
      [180:188] gait_phase          (4×2D)  -> (-sin, -cos)  [半周期 π 相位翻转]
  - d435i_scan (24D, GridPatternCfg size=[0.75, 0.45], res=0.15, ordering='xy'):
      shape (4_y, 6_x) -> flip dim=1 (y -> -y)
  - privileged (27D):
      [0:3]   base_lin_vel        (3D)      -> (+vx, -vy, +vz)
      [3:19]  height_scan         (4×4)     -> flip dim=1 (y -> -y)
      [19:25] foot_contact_forces (2×3D)    -> swap(L,R) * (+fx, -fy, +fz)
      [25:27] phys_params         (2D)      -> unchanged (friction, mass_delta)
  - actions (12D):
      [L0..L5, R0..R5] -> swap(L,R) * [+1, -1, -1, +1, +1, -1]
"""
from __future__ import annotations

from typing import Optional

import torch

# G1 12-DoF 关节顺序：[hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll] × (L, R)
_JOINT_SWAP_IDX = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]
_JOINT_SIGN = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0]


def mirror_actions_12(actions: torch.Tensor) -> torch.Tensor:
    """对 12D 关节位置增量动作做矢状面左右镜像（对合变换：M(M(a)) == a）。"""
    sign = actions.new_tensor(_JOINT_SIGN)
    return actions[..., _JOINT_SWAP_IDX] * sign


def _mirror_vec3_hist(x: torch.Tensor, signs: tuple[float, float, float]) -> torch.Tensor:
    """镜像 term-major (B, H*3) 向量历史。"""
    bsz = x.shape[0]
    s = x.new_tensor(signs)
    return (x.reshape(bsz, -1, 3) * s).reshape(bsz, -1)


def _mirror_joints_hist(x: torch.Tensor) -> torch.Tensor:
    """镜像 term-major (B, H*12) 关节历史。"""
    bsz = x.shape[0]
    return mirror_actions_12(x.reshape(bsz, -1, 12)).reshape(bsz, -1)


def mirror_student_47(obs_47: torch.Tensor) -> torch.Tensor:
    """镜像单帧 47D 本体观测（history_length=1）。"""
    ang_vel = obs_47[..., 0:3] * obs_47.new_tensor((-1.0, 1.0, -1.0))
    proj_grav = obs_47[..., 3:6] * obs_47.new_tensor((1.0, -1.0, 1.0))
    cmd_vel = obs_47[..., 6:9] * obs_47.new_tensor((1.0, -1.0, -1.0))
    q_pos = mirror_actions_12(obs_47[..., 9:21])
    q_vel = mirror_actions_12(obs_47[..., 21:33])
    last_act = mirror_actions_12(obs_47[..., 33:45])
    gait_clk = -obs_47[..., 45:47]
    return torch.cat([ang_vel, proj_grav, cmd_vel, q_pos, q_vel, last_act, gait_clk], dim=-1)


def mirror_student_188(obs_188: torch.Tensor) -> torch.Tensor:
    """镜像 188D 本体 4 帧历史观测。"""
    ang_vel = _mirror_vec3_hist(obs_188[..., 0:12], (-1.0, 1.0, -1.0))
    proj_grav = _mirror_vec3_hist(obs_188[..., 12:24], (1.0, -1.0, 1.0))
    cmd_vel = _mirror_vec3_hist(obs_188[..., 24:36], (1.0, -1.0, -1.0))
    q_pos = _mirror_joints_hist(obs_188[..., 36:84])
    q_vel = _mirror_joints_hist(obs_188[..., 84:132])
    last_act = _mirror_joints_hist(obs_188[..., 132:180])
    # 左右互补步态时钟相差 π: sin(φ+π)=-sin(φ), cos(φ+π)=-cos(φ)
    gait_clk = -obs_188[..., 180:188]
    return torch.cat([ang_vel, proj_grav, cmd_vel, q_pos, q_vel, last_act, gait_clk], dim=-1)


def mirror_d435i_24(scan_24: torch.Tensor) -> torch.Tensor:
    """镜像 24D 前向高程栅格 (ordering='xy', 4 行 y × 6 列 x)。"""
    bsz = scan_24.shape[0]
    return scan_24.reshape(bsz, 4, 6).flip(dims=[1]).reshape(bsz, 24)


def mirror_privileged_27(priv_27: torch.Tensor) -> torch.Tensor:
    """镜像 27D 特权观测。"""
    bsz = priv_27.shape[0]
    lin_vel = priv_27[..., 0:3] * priv_27.new_tensor((1.0, -1.0, 1.0))
    h_scan = priv_27[..., 3:19].reshape(bsz, 4, 4).flip(dims=[1]).reshape(bsz, 16)
    f_l = priv_27[..., 19:22]
    f_r = priv_27[..., 22:25]
    f_sign = priv_27.new_tensor((1.0, -1.0, 1.0))
    # 互换左右足接触力并翻转 y 分量
    feet_f = torch.cat([f_r * f_sign, f_l * f_sign], dim=-1)
    phys = priv_27[..., 25:27]
    return torch.cat([lin_vel, h_scan, feet_f, phys], dim=-1)


def mirror_policy_212(obs_212: torch.Tensor) -> torch.Tensor:
    """镜像 212D Actor 部署观测 (188D 本体历史 + 24D D435i 深度栅格)。"""
    return torch.cat([mirror_student_188(obs_212[..., :188]), mirror_d435i_24(obs_212[..., 188:212])], dim=-1)


def mirror_critic_239(obs_239: torch.Tensor) -> torch.Tensor:
    """镜像 239D Critic 特权观测 (212D + 27D 特权)。"""
    return torch.cat([mirror_policy_212(obs_239[..., :212]), mirror_privileged_27(obs_239[..., 212:239])], dim=-1)


def data_augmentation_func_g1_parkour(
    env=None,
    obs=None,
    actions: Optional[torch.Tensor] = None,
):
    """
    rsl_rl PPO 原生 symmetry_cfg 回调函数：
    将原始样本与矢状面左右镜像样本沿 batch 维拼接为 2× 大小（支持 TensorDict 或普通 Tensor）。
    """
    out_obs = None
    if obs is not None:
        if hasattr(obs, "keys") and hasattr(obs, "batch_size"):
            # TensorDict 接口（rsl_rl v2.x/v3.x 标准）
            mirrored = {}
            for k in obs.keys():
                t = obs[k]
                if t.shape[-1] == 212:
                    t_m = mirror_policy_212(t)
                elif t.shape[-1] == 239:
                    t_m = mirror_critic_239(t)
                elif t.shape[-1] == 188:
                    t_m = mirror_student_188(t)
                elif t.shape[-1] == 24:
                    t_m = mirror_d435i_24(t)
                elif t.shape[-1] == 47:
                    t_m = mirror_student_47(t)
                elif t.shape[-1] == 27:
                    t_m = mirror_privileged_27(t)
                else:
                    raise ValueError(f"未识别的观测分组维度: key={k}, shape={tuple(t.shape)}")
                mirrored[k] = torch.cat([t, t_m], dim=0)
            bsz_new = obs.batch_size[0] * 2
            out_obs = obs.__class__(mirrored, batch_size=[bsz_new], device=obs.device)
        else:
            t_m = mirror_critic_239(obs) if obs.shape[-1] == 239 else mirror_policy_212(obs)
            out_obs = torch.cat([obs, t_m], dim=0)

    out_actions = None
    if actions is not None:
        out_actions = torch.cat([actions, mirror_actions_12(actions)], dim=0)

    return out_obs, out_actions
