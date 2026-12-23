"""
06_sim2real_hardened Stage 3：标准 100-Trials 盲测 + Sim-to-Real 恶劣真机压力同台对比考场
包含两部分验证（绝不修改只读 src/envs/）：
  Part A — 标准黄金考场基准测试（src/envs/g1_12dof_mujoco_arena.py）：
    - 在与 05_g1_12dof_aligned_distill 完全相同的 100-Trials × 3 Seeds 协议下验证兼容性与性能无退化，
      生成标准 eval/benchmark_results.json 并入主榜与 LaTeX 导出。
  Part B — Sim-to-Real 恶劣真机压力考场（HarshSim2RealG1Arena）：
    - 同时注入 4 重真机鸿沟：
      1) 10~25 ms 随机亚步控制延迟 (4~10 substeps @ 2.5ms)
      2) ±15% 随机执行器 Kp/Kd 增益漂移
      3) 0.15~0.55 Nm 关节静摩擦 + 0.05~0.25 Nms/rad 黏性阻尼扰动
      4) ±2.0 cm 随机连续微凹凸 hfield 地面（内存中基于原 g1_12dof.xml 注入，零修改 src/envs）
      5) 40~120 N 随机推力 + 摩擦/负载漂移
    - 同台对比：
      [Baseline] 05_g1_12dof_aligned_distill (run_g1_12dof_v5，纯平地训得)
      [Hardened] 06_sim2real_hardened (run_g1_sim2real_01，全域加固训得)
      [Hardened + C++ Guard] 06_sim2real_hardened + C++17 实时安全保护环 (libsafety_guard.so)
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import mujoco
import numpy as np
import onnxruntime as ort

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if os.path.join(ALGO_DIR, "cpp_safety_guard") not in sys.path:
    sys.path.insert(0, os.path.join(ALGO_DIR, "cpp_safety_guard"))

from safety_guard_py import CppSafetyGuard  # noqa: E402
from src.envs.g1_12dof_mujoco_arena import (  # noqa: E402
    ASSETS_DIR,
    G1_12_DEFAULT_POS,
    G1_12_KD,
    G1_12_KP,
    UnitreeG112DoFMuJoCoArena,
    _quat_rotate_inverse,
)


def _build_hfield_scene_xml(roughness_grid_n: int = 65) -> str:
    """基于只读官方 g1_12dof.xml 在内存中构建带 ±2cm 微凹凸高度场 (hfield) 的 MuJoCo 场景 XML。"""
    g1_xml_path = os.path.join(ASSETS_DIR, "g1_12dof.xml").replace("\\", "/")
    with open(g1_xml_path, "r", encoding="utf-8") as f:
        xml_text = f.read()

    mesh_dir = os.path.join(ASSETS_DIR, "meshes").replace("\\", "/")
    xml_text = xml_text.replace('meshdir="meshes/"', f'meshdir="{mesh_dir}/"')
    xml_text = xml_text.replace('meshdir="meshes"', f'meshdir="{mesh_dir}/"')

    # 在 <asset> 中注入 16m x 16m 微凹凸高度场，在 <worldbody> 中注入 hfield floor geom
    hfield_asset = (
        f'  <hfield name="micro_rough_hf" nrow="{roughness_grid_n}" ncol="{roughness_grid_n}" '
        f'size="8.0 8.0 0.04 0.1"/>\n  '
    )
    xml_text = xml_text.replace("<asset>", "<asset>\n" + hfield_asset, 1)

    floor_geom = (
        '    <geom name="floor" type="hfield" hfield="micro_rough_hf" pos="0 0 -0.02" '
        'condim="3" friction="1.0 0.005 0.0001" rgba="0.22 0.25 0.30 1"/>\n'
    )
    xml_text = xml_text.replace("<worldbody>", "<worldbody>\n" + floor_geom, 1)
    return xml_text


def _generate_smooth_micro_heightfield(rng: np.random.Generator, n: int = 65, amp_m: float = 0.02) -> np.ndarray:
    """生成连续平滑的微凹凸地面高程 (归一化到 [0, 1]，对应 pos_z=-0.02 + 0.04*[0..1] = [-0.02, +0.02] m)。"""
    raw = rng.uniform(-1.0, 1.0, size=(n, n))
    # 3x3 平滑滤波使凹凸连续可踩，模拟真实路面起伏与地垫接缝而非高频锯齿
    padded = np.pad(raw, 1, mode="reflect")
    smooth = (
        padded[:-2, :-2] + 2.0 * padded[:-2, 1:-1] + padded[:-2, 2:]
        + 2.0 * padded[1:-1, :-2] + 4.0 * padded[1:-1, 1:-1] + 2.0 * padded[1:-1, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    ) / 16.0
    # 中心保留 0.35m 半径温和过渡，整体归一化到 [0.5 - scale, 0.5 + scale]
    max_abs = max(1e-6, float(np.max(np.abs(smooth))))
    norm = 0.5 + 0.5 * (amp_m / 0.02) * (smooth / max_abs)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


class HarshSim2RealG1Arena(UnitreeG112DoFMuJoCoArena):
    """集成了控制延迟、PD增益漂移、关节静摩擦与 ±2cm 微凹凸高度场的真机压力考场。"""

    def __init__(
        self,
        obs_mode: str = "student_47_hist4",
        gait_period: float = 0.6,
        action_scale: float = 0.25,
        use_cpp_guard: bool = False,
        grid_n: int = 65,
    ):
        # 用父类的 __init__ 初始化基础字段后替换为内存 hfield 模型（不触碰磁盘文件）
        super().__init__(obs_mode=obs_mode, gait_period=gait_period, action_scale=action_scale)
        self.grid_n = grid_n
        xml_str = _build_hfield_scene_xml(roughness_grid_n=grid_n)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.model.opt.timestep = float(self.sim_dt)
        self.data = mujoco.MjData(self.model)

        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.base_pelvis_mass = float(self.model.body_mass[self.pelvis_body_id])

        self.mj_qpos_adr = []
        self.mj_dof_adr = []
        self.isaac_act_ids = []
        self.act_torque_low = np.full(self.model.nu, -139.0, dtype=np.float64)
        self.act_torque_high = np.full(self.model.nu, 139.0, dtype=np.float64)
        jnt_to_act = {}
        for act_id in range(self.model.nu):
            jnt_id = int(self.model.actuator_trnid[act_id, 0])
            jnt_to_act[jnt_id] = act_id
            if self.model.jnt_actfrclimited[jnt_id]:
                self.act_torque_low[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 0])
                self.act_torque_high[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 1])

        from src.envs.g1_12dof_mujoco_arena import G1_12_JOINTS
        for name in G1_12_JOINTS:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.isaac_act_ids.append(jnt_to_act[jnt_id])
            self.mj_qpos_adr.append(int(self.model.jnt_qposadr[jnt_id]))
            self.mj_dof_adr.append(int(self.model.jnt_dofadr[jnt_id]))

        self.use_cpp_guard = bool(use_cpp_guard)
        self.guard: Optional[CppSafetyGuard] = (
            CppSafetyGuard(
                action_scale=action_scale,
                max_delta_q_per_step=0.90,
                tilt_estop_deg=58.0,
                torque_safety_ratio=0.96,
                latch_estop=True,
            )
            if self.use_cpp_guard
            else None
        )

        # 运行时注入的真实物理扰动状态
        self.kp_active = G1_12_KP.astype(np.float64).copy()
        self.kd_active = G1_12_KD.astype(np.float64).copy()
        self.joint_static_friction = np.zeros(12, dtype=np.float64)
        self.joint_extra_damping = np.zeros(12, dtype=np.float64)
        self.delay_substeps = 6  # 默认 15ms (6 * 2.5ms)
        self._target_q_hist = np.tile(G1_12_DEFAULT_POS.astype(np.float64), (3, 1))

    def reset_harsh(
        self,
        rng: np.random.Generator,
        friction: float,
        payload_mass_kg: float,
        cmd_vel: np.ndarray,
        delay_substeps: int,
        kp_scale: np.ndarray,
        kd_scale: np.ndarray,
        static_friction_nm: np.ndarray,
        extra_damping: np.ndarray,
        terrain_amp_m: float = 0.02,
    ) -> np.ndarray:
        hf_data = _generate_smooth_micro_heightfield(rng, n=self.grid_n, amp_m=terrain_amp_m)
        self.model.hfield_data[:] = hf_data.ravel()

        self.kp_active = G1_12_KP.astype(np.float64) * kp_scale
        self.kd_active = G1_12_KD.astype(np.float64) * kd_scale
        self.joint_static_friction = static_friction_nm.astype(np.float64)
        self.joint_extra_damping = extra_damping.astype(np.float64)
        self.delay_substeps = int(delay_substeps)
        self._target_q_hist = np.tile(G1_12_DEFAULT_POS.astype(np.float64), (3, 1))

        obs = super().reset(friction=friction, payload_mass_kg=payload_mass_kg, cmd_vel=cmd_vel)
        # 微抬初始落脚高度 +2cm 防止落入局部高程突起处
        self.data.qpos[2] = 0.805
        mujoco.mj_forward(self.model, self.data)
        if self.obs_mode == "student_47_hist4":
            terms = self._compute_student_terms_47()
            for buf, term in zip(self._hist_buffers, terms):
                buf.clear()
                for _ in range(self.history_length):
                    buf.append(term.copy())
            obs = self.get_obs()

        if self.guard is not None:
            self.guard.reset()
            self.guard.set_pd_gains(self.kp_active, self.kd_active)
        return obs

    def step(self, action_12: np.ndarray) -> Dict[str, object]:
        raw_act = np.clip(np.asarray(action_12, dtype=np.float64), -10.0, 10.0)
        q_now = np.array([self.data.qpos[adr] for adr in self.mj_qpos_adr], dtype=np.float64)
        dq_now = np.array([self.data.qvel[adr] for adr in self.mj_dof_adr], dtype=np.float64)
        quat_now = self.data.qpos[3:7]
        proj_grav_now = _quat_rotate_inverse(quat_now, np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float64)

        estop_active = False
        if self.guard is not None:
            safe_act, safe_q_des, _, _, estop_active = self.guard.filter_control_step(
                raw_act, q_now, dq_now, proj_grav_now
            )
            action = safe_act.astype(np.float32)
            target_q_cmd = safe_q_des
        else:
            action = raw_act.astype(np.float32)
            target_q_cmd = G1_12_DEFAULT_POS.astype(np.float64) + self.action_scale * action.astype(np.float64)

        # 压入延迟队列 [k-2, k-1, k]
        self._target_q_hist[0] = self._target_q_hist[1]
        self._target_q_hist[1] = self._target_q_hist[2]
        self._target_q_hist[2] = target_q_cmd

        for sub_idx in range(self.decimation):
            # 精确亚步级控制延迟 (sim_dt=2.5ms, decimation=8 -> 1 control step = 8 substeps)
            frames_ago = max(0, min(2, (self.delay_substeps - sub_idx + 7) // 8))
            delayed_q_des = self._target_q_hist[2 - frames_ago]

            q_sub = np.array([self.data.qpos[adr] for adr in self.mj_qpos_adr], dtype=np.float64)
            dq_sub = np.array([self.data.qvel[adr] for adr in self.mj_dof_adr], dtype=np.float64)

            if self.guard is not None:
                tau_12, _ = self.guard.filter_substep_torques(delayed_q_des, q_sub, dq_sub, estop_active)
            else:
                tau_12 = self.kp_active * (delayed_q_des - q_sub) - self.kd_active * dq_sub

            # 注入真实电机端库仑静摩擦与黏性阻尼损耗（在安全包络内叠加物理摩擦扰动）
            fric_drag = self.joint_static_friction * np.tanh(dq_sub / 0.05) + self.joint_extra_damping * dq_sub
            tau_net = tau_12 - fric_drag

            ctrl = np.zeros(self.model.nu, dtype=np.float64)
            for i, act_id in enumerate(self.isaac_act_ids):
                ctrl[act_id] = tau_net[i]
            ctrl = np.clip(ctrl, self.act_torque_low, self.act_torque_high)
            self.data.ctrl[:] = ctrl
            mujoco.mj_step(self.model, self.data)

        cur_torques = self.data.ctrl.astype(np.float32).copy()
        torque_diff = float(np.linalg.norm(cur_torques - self.last_torques))
        self.last_torques = cur_torques
        self.last_action = raw_act.astype(np.float32).copy()
        self.step_count += 1
        if self.obs_mode == "student_47_hist4":
            terms = self._compute_student_terms_47()
            for buf, term in zip(self._hist_buffers, terms):
                buf.append(term.copy())

        quat = self.data.qpos[3:7]
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        pelvis_height = float(self.data.qpos[2])
        fallen = bool(pelvis_height < 0.45 or proj_grav[2] > -0.5)
        lin_vel_body = _quat_rotate_inverse(quat, self.data.qvel[:3])
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)

        return {
            "obs": self.get_obs(),
            "pelvis_height": pelvis_height,
            "fallen": fallen,
            "lin_vel": lin_vel_body,
            "ang_vel": ang_vel_body,
            "torque_diff": torque_diff,
        }


def _load_onnx(onnx_path: str):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_dim = int(in_meta.shape[1]) if len(in_meta.shape) > 1 and isinstance(in_meta.shape[1], int) else 47
    out_name = sess.get_outputs()[0].name
    obs_mode = "student_47_hist4" if in_dim == 188 else "student_47"

    def policy_fn(obs: np.ndarray) -> np.ndarray:
        return sess.run([out_name], {in_name: obs[None, :]})[0][0]

    return policy_fn, obs_mode, in_dim


def run_standard_seed_trials(
    arena: UnitreeG112DoFMuJoCoArena,
    policy_fn,
    seed: int,
    num_trials: int = 100,
    horizon_steps: int = 200,
) -> dict:
    rng = np.random.default_rng(seed)
    survived = 0
    survival_times, vel_sq_errors, torque_diffs, final_heights = [], [], [], []
    for _ in range(num_trials):
        friction = float(rng.uniform(0.5, 1.25))
        payload = float(rng.uniform(-1.0, 2.0))
        cmd_vel = np.array([rng.uniform(0.0, 0.8), rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)], dtype=np.float32)
        push_step = int(rng.integers(30, 100))
        push_dur = 6
        push_mag = float(rng.uniform(40.0, 120.0))
        push_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        push_force = np.array([push_mag * np.cos(push_angle), push_mag * np.sin(push_angle)], dtype=np.float32)

        obs = arena.reset(friction=friction, payload_mass_kg=payload, cmd_vel=cmd_vel)
        fallen = False
        steps_alive = 0
        trial_vel_err, trial_tau_diff = [], []
        last_h = 0.78
        for step in range(horizon_steps):
            if step == push_step:
                arena.apply_external_push(push_force)
            elif step == push_step + push_dur:
                arena.clear_external_push()
            info = arena.step(policy_fn(obs))
            obs = info["obs"]
            last_h = float(info["pelvis_height"])
            vel_pred = np.array([info["lin_vel"][0], info["lin_vel"][1], info["ang_vel"][2]], dtype=np.float32)
            trial_vel_err.append(float(np.mean((vel_pred - cmd_vel) ** 2)))
            trial_tau_diff.append(float(info["torque_diff"]))
            steps_alive += 1
            if info["fallen"]:
                fallen = True
                break
        if not fallen:
            survived += 1
        survival_times.append(steps_alive * arena.control_dt)
        vel_sq_errors.append(float(np.sqrt(np.mean(trial_vel_err))))
        torque_diffs.append(float(np.mean(trial_tau_diff)))
        final_heights.append(last_h)
    return {
        "cfr_pct": 100.0 * survived / num_trials,
        "survival_sec": float(np.mean(survival_times)),
        "vel_rmse": float(np.mean(vel_sq_errors)),
        "torque_smoothness": float(np.mean(torque_diffs)),
        "final_pelvis_height": float(np.mean(final_heights)),
    }


def run_harsh_seed_trials(
    arena: HarshSim2RealG1Arena,
    policy_fn,
    seed: int,
    num_trials: int = 100,
    horizon_steps: int = 200,
) -> dict:
    rng = np.random.default_rng(seed)
    survived = 0
    survival_times, vel_sq_errors, torque_diffs, final_heights = [], [], [], []
    for _ in range(num_trials):
        friction = float(rng.uniform(0.5, 1.25))
        payload = float(rng.uniform(-1.0, 2.0))
        cmd_vel = np.array([rng.uniform(0.0, 0.8), rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)], dtype=np.float32)
        push_step = int(rng.integers(30, 100))
        push_dur = 6
        push_mag = float(rng.uniform(40.0, 120.0))
        push_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        push_force = np.array([push_mag * np.cos(push_angle), push_mag * np.sin(push_angle)], dtype=np.float32)

        # 真机恶劣域随机化参数（固定种子下保证跨算法完全同题公平评测）
        delay_substeps = int(rng.integers(4, 11))  # 4..10 * 2.5ms = 10..25ms
        kp_scale = rng.uniform(0.85, 1.15, size=12)
        kd_scale = rng.uniform(0.85, 1.15, size=12)
        static_fric = rng.uniform(0.15, 0.55, size=12)
        extra_damp = rng.uniform(0.05, 0.25, size=12)

        obs = arena.reset_harsh(
            rng=rng,
            friction=friction,
            payload_mass_kg=payload,
            cmd_vel=cmd_vel,
            delay_substeps=delay_substeps,
            kp_scale=kp_scale,
            kd_scale=kd_scale,
            static_friction_nm=static_fric,
            extra_damping=extra_damp,
            terrain_amp_m=0.02,
        )
        fallen = False
        steps_alive = 0
        trial_vel_err, trial_tau_diff = [], []
        last_h = 0.78
        for step in range(horizon_steps):
            if step == push_step:
                arena.apply_external_push(push_force)
            elif step == push_step + push_dur:
                arena.clear_external_push()
            info = arena.step(policy_fn(obs))
            obs = info["obs"]
            last_h = float(info["pelvis_height"])
            vel_pred = np.array([info["lin_vel"][0], info["lin_vel"][1], info["ang_vel"][2]], dtype=np.float32)
            trial_vel_err.append(float(np.mean((vel_pred - cmd_vel) ** 2)))
            trial_tau_diff.append(float(info["torque_diff"]))
            steps_alive += 1
            if info["fallen"]:
                fallen = True
                break
        if not fallen:
            survived += 1
        survival_times.append(steps_alive * arena.control_dt)
        vel_sq_errors.append(float(np.sqrt(np.mean(trial_vel_err))))
        torque_diffs.append(float(np.mean(trial_tau_diff)))
        final_heights.append(last_h)

    res = {
        "cfr_pct": 100.0 * survived / num_trials,
        "survival_sec": float(np.mean(survival_times)),
        "vel_rmse": float(np.mean(vel_sq_errors)),
        "torque_smoothness": float(np.mean(torque_diffs)),
        "final_pelvis_height": float(np.mean(final_heights)),
    }
    if arena.guard is not None:
        res["guard_stats"] = arena.guard.get_stats()
    return res


def _agg(seed_results: List[dict]) -> dict:
    keys = ["cfr_pct", "survival_sec", "vel_rmse", "torque_smoothness", "final_pelvis_height"]
    out = {}
    for k in keys:
        vals = [r[k] for r in seed_results]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def main():
    parser = argparse.ArgumentParser(description="06_sim2real_hardened 标准盲测 + 真机恶劣考场同台对比")
    parser.add_argument("--run_id", type=str, default="run_g1_sim2real_01", help="06 算法舱 Run ID")
    parser.add_argument("--baseline_run_id", type=str, default="run_g1_12dof_v5", help="05 对照平地 Run ID")
    parser.add_argument("--trials", type=int, default=100, help="每个随机种子的测试次数")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="随机种子列表")
    args = parser.parse_args()

    run_dir = os.path.join(ALGO_DIR, "runs", args.run_id)
    onnx_06 = os.path.join(run_dir, "checkpoints", "g1_sim2real_student.onnx")
    if not os.path.exists(onnx_06):
        raise FileNotFoundError(f"未找到 06 加固策略 ONNX: {onnx_06}")

    meta_06 = {}
    meta_06_path = os.path.join(run_dir, "run_meta.json")
    if os.path.exists(meta_06_path):
        with open(meta_06_path, "r", encoding="utf-8") as f:
            meta_06 = json.load(f)
    scale_06 = float(meta_06.get("action_scale", 0.25))
    period_06 = float(meta_06.get("gait_period", 0.6))
    pol_06, mode_06, dim_06 = _load_onnx(onnx_06)

    print("=" * 82)
    print(f"[Part A] 标准黄金基准考场 100-Trials 盲测: 06_sim2real_hardened ({args.run_id}, {dim_06}D)")
    print("=" * 82)
    std_arena = UnitreeG112DoFMuJoCoArena(obs_mode=mode_06, gait_period=period_06, action_scale=scale_06)
    std_seeds, pd_seeds = [], []
    pure_pd = lambda _o: np.zeros(std_arena.num_actions, dtype=np.float32)
    for s in args.seeds:
        r_06 = run_standard_seed_trials(std_arena, pol_06, seed=s, num_trials=args.trials)
        r_pd = run_standard_seed_trials(std_arena, pure_pd, seed=s, num_trials=args.trials)
        std_seeds.append(r_06)
        pd_seeds.append(r_pd)
        print(f"  [Seed {s}] 06_sim2real CFR={r_06['cfr_pct']:.1f}% Surv={r_06['survival_sec']:.2f}s VelRMSE={r_06['vel_rmse']:.3f} | Pure-PD CFR={r_pd['cfr_pct']:.1f}%")

    std_agg = _agg(std_seeds)
    pd_agg = _agg(pd_seeds)

    # Part B: 同台真机恶劣压力考场对比
    onnx_05 = os.path.join(ROOT_DIR, "algorithms", "05_g1_12dof_aligned_distill", "runs", args.baseline_run_id, "checkpoints", "g1_12dof_student_policy.onnx")
    harsh_results = {}
    print("\n" + "=" * 82)
    print("[Part B] Sim-to-Real 恶劣真机压力考场同台对比 (10~25ms 延迟 + ±15% PD + 静摩擦 + ±2cm 凹凸)")
    print("=" * 82)

    candidates = []
    if os.path.exists(onnx_05):
        pol_05, mode_05, _ = _load_onnx(onnx_05)
        candidates.append(("v5_flat_no_guard", "05 v5 平地策略 (无C++护盾)", pol_05, mode_05, False))
    candidates.append(("06_hardened_no_guard", "06 加固策略 (无C++护盾)", pol_06, mode_06, False))
    candidates.append(("06_hardened_with_cpp_guard", "06 加固策略 + C++17 实时安全保护环", pol_06, mode_06, True))

    for key, title, pol_fn, mode_str, use_guard in candidates:
        h_arena = HarshSim2RealG1Arena(
            obs_mode=mode_str, gait_period=period_06, action_scale=scale_06, use_cpp_guard=use_guard
        )
        s_res = []
        guard_totals = {"total_steps": 0, "estop_steps": 0, "soft_limit_events": 0, "rate_limit_events": 0, "torque_clamp_events": 0, "nan_sanitize_events": 0}
        for s in args.seeds:
            r = run_harsh_seed_trials(h_arena, pol_fn, seed=s, num_trials=args.trials)
            s_res.append(r)
            if "guard_stats" in r:
                for gk in guard_totals:
                    guard_totals[gk] += r["guard_stats"].get(gk, 0)
        agg = _agg(s_res)
        agg["title"] = title
        if use_guard:
            agg["guard_stats_total"] = guard_totals
        harsh_results[key] = agg
        print(
            f"  [{title}] CFR={agg['cfr_pct_mean']:.2f}±{agg['cfr_pct_std']:.2f}% "
            f"| Surv={agg['survival_sec_mean']:.3f}s | VelRMSE={agg['vel_rmse_mean']:.3f} "
            f"| Smooth={agg['torque_smoothness_mean']:.2f}"
            + (f" | Guard={guard_totals}" if use_guard else "")
        )

    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    summary = {
        "algo_id": "06_sim2real_hardened",
        "run_id": args.run_id,
        "robot": "unitree_g1_12dof",
        "protocol": f"g1_sim2real_188d_{args.trials}trials_{len(args.seeds)}seeds",
        "trials_per_seed": args.trials,
        "seeds": args.seeds,
        "cfr_pct": f"{std_agg['cfr_pct_mean']:.2f} ± {std_agg['cfr_pct_std']:.2f}",
        "survival_sec": f"{std_agg['survival_sec_mean']:.3f} ± {std_agg['survival_sec_std']:.3f}",
        "vel_rmse": f"{std_agg['vel_rmse_mean']:.3f} ± {std_agg['vel_rmse_std']:.3f}",
        "torque_smoothness": f"{std_agg['torque_smoothness_mean']:.2f} ± {std_agg['torque_smoothness_std']:.2f}",
        "final_pelvis_height": std_agg["final_pelvis_height_mean"],
        "student_distill_onnx": std_agg,
        "pure_pd_baseline": pd_agg,
        "harsh_sim2real_benchmark": harsh_results,
    }
    out_json = os.path.join(eval_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n✓ 标准盲测与真机压力考场对比结果已写入: {out_json}")


if __name__ == "__main__":
    main()
