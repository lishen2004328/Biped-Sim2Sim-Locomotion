"""
09_skydive_rua_brain 专项验证：07(平地抗推) ↔ 08(爬高楼梯) ↔ 07(平地抗推) 复合多段热切换考场
严格构建独立内存 XML（绝不修改只读 src/envs/）：
  阶段 1 [x: 0.0 -> 2.2m]：平地起跑 + t=1.6s 触发第 1 波 95N×0.14s 飞球横推（考验 07 专家）
  阶段 2 [x: 2.2 -> 7.2m]：6 级上行 + 1.2m 顶台 + 6 级下行楼梯 (0.08~0.11m)，考验 07->08 自动热切
  阶段 3 [x: 7.2 -> 11.5m]：下楼回平地后自动 08->07 切回平地，+ 二次 95N×0.14s 飞球斜推！

定量对比 4 组方案（严格判定 |y|>=2.45m 出桥即坠崖）：
  1. only_07_flat      : 全程锁死 07 平地专家
  2. only_08_stairs    : 全程锁死 08 楼梯专家
  3. hard_switch_no_bl : 自动热切但 blend_steps=1（硬切无过渡，测力矩阶跃峰值）
  4. smooth_rua_switch : 09 完整版（D435i 滞回路由 + 300ms 余弦交叉淡入 + 5Hz 异步中线纠偏）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional

import mujoco
import numpy as np

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
PARKOUR_DIR = os.path.join(ROOT_DIR, "algorithms", "08_extreme_terrain_parkour")
for p in (ROOT_DIR, PARKOUR_DIR, ALGO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from async_command_bus import AsyncCommandBus  # noqa: E402
from mujoco_parkour_arena import MuJoCoParkourArena  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from src.envs.g1_12dof_mujoco_arena import ASSETS_DIR, G1_12_DEFAULT_POS, G1_12_JOINTS  # noqa: E402
from visual_centerline_brain import VisualCenterlineBrain  # noqa: E402


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def build_composite_xml(step_height: float = 0.095, half_w: float = 2.5) -> str:
    """构建 平地(0~2.2m) → 6上+顶台+6下楼梯(2.2~7.24m) → 平地(7.24~12.0m) 复合赛道 XML。"""
    g1_xml_path = os.path.join(ASSETS_DIR, "g1_12dof.xml").replace("\\", "/")
    with open(g1_xml_path, "r", encoding="utf-8") as f:
        xml_text = f.read()
    mesh_dir = os.path.join(ASSETS_DIR, "meshes").replace("\\", "/")
    xml_text = xml_text.replace('meshdir="meshes/"', f'meshdir="{mesh_dir}/"')
    xml_text = xml_text.replace('meshdir="meshes"', f'meshdir="{mesh_dir}/"')

    vis_block = (
        '  <visual>\n'
        '    <headlight diffuse="0.62 0.62 0.62" ambient="0.22 0.22 0.22" specular="0.70 0.70 0.70"/>\n'
        '    <global azimuth="-135" elevation="-16" offwidth="1280" offheight="960"/>\n'
        '  </visual>\n'
    )
    tex_block = (
        '  <texture type="skybox" builtin="gradient" rgb1="0.09 0.13 0.21" rgb2="0.02 0.03 0.06" width="256" height="256"/>\n'
        '  <texture type="2d" name="base_grid" builtin="checker" mark="edge" rgb1="0.22 0.26 0.34" rgb2="0.16 0.19 0.26" markrgb="0.45 0.56 0.70" width="300" height="300"/>\n'
        '  <material name="base_mat" texture="base_grid" texuniform="true" texrepeat="6 6" reflectance="0.1"/>\n'
    )
    xml_text = xml_text.replace("<asset>", vis_block + "<asset>\n" + tex_block, 1)

    geoms: List[str] = [
        '    <light pos="5.0 -3.0 6.0" dir="-0.3 0.3 -1.0" directional="true" castshadow="true"/>',
        '    <geom name="terrain_floor" group="4" type="plane" pos="0 0 -0.35" size="25 25 0.1" condim="3" friction="1.0 0.005 0.0001" material="base_mat"/>',
        # 阶段 1 平地起跑区 [-1.0, 2.2] (顶面 z=0)
        f'    <geom name="flat_start" group="4" type="box" pos="0.60 0 -0.175" size="1.60 {half_w:.2f} 0.175" condim="3" friction="1.0 0.005 0.0001" rgba="0.28 0.42 0.52 1"/>',
    ]
    # 阶段 2 楼梯区: 6级上 [2.20, 4.12] + 顶台 [4.12, 5.32] + 6级下 [5.32, 7.24]
    cur_x, step_w, num_up = 2.20, 0.32, 6
    for i in range(1, num_up + 1):
        top_z = i * step_height
        hh = (top_z + 0.35) / 2.0
        cx = cur_x + step_w * (i - 0.5)
        geoms.append(
            f'    <geom name="stair_up_{i}" group="4" type="box" pos="{cx:.4f} 0 {top_z - hh:.4f}" '
            f'size="{step_w/2:.4f} {half_w:.2f} {hh:.4f}" condim="3" friction="1.0 0.005 0.0001" '
            f'rgba="{0.36+0.05*i:.2f} {0.42+0.03*i:.2f} {0.56-0.02*i:.2f} 1"/>'
        )
    plat_x = cur_x + num_up * step_w + 0.60
    top_z = num_up * step_height
    hh = (top_z + 0.35) / 2.0
    geoms.append(
        f'    <geom name="stair_top" group="4" type="box" pos="{plat_x:.4f} 0 {top_z - hh:.4f}" '
        f'size="0.60 {half_w:.2f} {hh:.4f}" condim="3" friction="1.0 0.005 0.0001" rgba="0.76 0.64 0.35 1"/>'
    )
    dn_start = cur_x + num_up * step_w + 1.20
    for i in range(1, num_up + 1):
        d_top = (num_up - i) * step_height
        dh = (d_top + 0.35) / 2.0
        cx = dn_start + step_w * (i - 0.5)
        geoms.append(
            f'    <geom name="stair_dn_{i}" group="4" type="box" pos="{cx:.4f} 0 {d_top - dh:.4f}" '
            f'size="{step_w/2:.4f} {half_w:.2f} {dh:.4f}" condim="3" friction="1.0 0.005 0.0001" rgba="0.40 0.52 0.66 1"/>'
        )
    # 阶段 3 终点平地区 [7.24, 12.24]
    end_start = dn_start + num_up * step_w
    geoms.append(
        f'    <geom name="flat_end" group="4" type="box" pos="{end_start + 2.50:.4f} 0 -0.175" '
        f'size="2.50 {half_w:.2f} 0.175" condim="3" friction="1.0 0.005 0.0001" rgba="0.26 0.48 0.44 1"/>'
    )
    xml_text = xml_text.replace("<worldbody>", "<worldbody>\n" + "\n".join(geoms) + "\n", 1)
    return xml_text


class CompositeSwitchArena(MuJoCoParkourArena):
    """复合多段 07↔08↔07 热切换物理考场（含两波飞球侧推与严格出桥判负）。"""

    def rebuild_composite(self, step_height: float, friction: float, payload_kg: float, cmd_vel: np.ndarray, delay_substeps: int = 5):
        xml_str = build_composite_xml(step_height=step_height, half_w=2.5)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.model.opt.timestep = float(self.sim_dt)
        self.data = mujoco.MjData(self.model)

        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.base_pelvis_mass = float(self.model.body_mass[self.pelvis_body_id])
        self.floor_geom_id = -1

        self.mj_qpos_adr, self.mj_dof_adr, self.isaac_act_ids = [], [], []
        self.act_torque_low = np.full(self.model.nu, -139.0, dtype=np.float64)
        self.act_torque_high = np.full(self.model.nu, 139.0, dtype=np.float64)
        jnt_to_act = {}
        for act_id in range(self.model.nu):
            jnt_id = int(self.model.actuator_trnid[act_id, 0])
            jnt_to_act[jnt_id] = act_id
            if self.model.jnt_actfrclimited[jnt_id]:
                self.act_torque_low[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 0])
                self.act_torque_high[act_id] = float(self.model.jnt_actfrcrange[jnt_id, 1])
        for name in G1_12_JOINTS:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.isaac_act_ids.append(jnt_to_act[jnt_id])
            self.mj_qpos_adr.append(int(self.model.jnt_qposadr[jnt_id]))
            self.mj_dof_adr.append(int(self.model.jnt_dofadr[jnt_id]))

        for gid in range(self.model.ngeom):
            if self.model.geom_group[gid] == 4:
                self.model.geom_friction[gid, 0] = float(friction)
                self.model.geom_priority[gid] = 1

        self.model.body_mass[self.pelvis_body_id] = max(2.0, self.base_pelvis_mass + float(payload_kg))
        self.delay_substeps = int(delay_substeps)
        self._target_q_hist = np.tile(G1_12_DEFAULT_POS.astype(np.float64), (3, 1))
        self.data.qpos[0:3] = np.array([0.0, 0.0, 0.79])
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        for i, adr in enumerate(self.mj_qpos_adr):
            self.data.qpos[adr] = float(G1_12_DEFAULT_POS[i])
        mujoco.mj_forward(self.model, self.data)
        self.last_action.fill(0.0)
        self.last_torques.fill(0.0)
        self.step_count = 0
        self.cmd_vel = np.asarray(cmd_vel, dtype=np.float32)
        terms = self._compute_student_terms_47()
        for buf, term in zip(self._hist_buffers, terms):
            buf.clear()
            for _ in range(self.history_length):
                buf.append(term.copy())
        if self.guard is not None:
            self.guard.reset()
        return self.get_parkour_obs()


def run_mode(mode: str, seed: int, num_trials: int = 20, horizon: int = 680) -> dict:
    arena = CompositeSwitchArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    blend = 1 if mode == "hard_switch_no_bl" else 15
    router = DualSkillRouter(blend_steps=blend, slope_enter_thresh=0.050, slope_exit_thresh=0.025, hysteresis_steps=10)
    bus = AsyncCommandBus(latency_sec=0.12, watchdog_timeout_sec=0.60, enable_watchdog=True)
    brain = VisualCenterlineBrain(brain_hz=5.0, k_y=0.22, k_yaw=1.00, max_wz=0.38, y_deadzone=0.10, max_target_yaw_deg=20.0)
    rng = np.random.default_rng(seed)

    pass_p1, pass_stairs, pass_all = 0, 0, 0
    edge_falls = 0
    max_switch_jumps, avg_switches, surv_secs, max_xs, route_accs = [], [], [], [], []

    for _ in range(num_trials):
        step_h = float(rng.uniform(0.08, 0.11))
        fric = float(rng.uniform(0.75, 1.10))
        payload = float(rng.uniform(-0.3, 1.0))
        base_vx = float(rng.uniform(0.60, 0.72))
        obs = arena.rebuild_composite(step_h, fric, payload, np.array([base_vx, 0.0, 0.0], dtype=np.float32), delay_substeps=int(rng.integers(4, 7)))
        router.reset(initial_skill="stairs" if mode == "only_08_stairs" else "flat")
        brain.target_vx = base_vx
        brain.reset()
        bus.safe_vx = base_vx
        bus.reset(sim_time=0.0, init_vx=base_vx)

        push1_done, push2_done = False, False
        push_until, push_vec = -1.0, np.zeros(3)
        fallen = False
        max_x = 0.0
        alive = 0
        prev_skill = router.active_skill
        sw_jumps = []
        correct_frames, total_frames = 0, 0

        for st in range(horizon):
            t = st * arena.control_dt
            px, py = float(arena.data.qpos[0]), float(arena.data.qpos[1])
            yaw = _yaw(arena.data.qpos[3:7])

            # 阶段 1 平地侧推 (x >= 0.8m) & 阶段 3 终点平地二次斜推 (x >= 8.0m)
            if not push1_done and px >= 0.80:
                push1_done = True
                sgn = 1.0 if rng.random() > 0.5 else -1.0
                push_vec = np.array([0.0, sgn * 95.0, 0.0])
                push_until = t + 0.14
            if not push2_done and px >= 8.00:
                push2_done = True
                sgn = 1.0 if rng.random() > 0.5 else -1.0
                push_vec = np.array([-30.0, sgn * 90.0, 0.0])
                push_until = t + 0.14
            arena.data.xfrc_applied[arena.pelvis_body_id, :3] = push_vec if t <= push_until else 0.0

            if mode == "only_07_flat":
                skill_req = "flat"
            elif mode == "only_08_stairs":
                skill_req = "stairs"
            elif mode == "hard_switch_no_bl":
                skill_req = "auto"
            else:
                dec = brain.maybe_decide(t, py, yaw, obs, topdown_rgb=None, enabled=True)
                if dec is not None:
                    bus.publish(t, **dec)
                active = bus.poll(t)
                arena.cmd_vel = np.array([active["vx"], active["vy"], active["wz"]], dtype=np.float32)
                skill_req = active["skill_req"]

            route = router.compute_action(obs, skill_req=skill_req)
            info = arena.step(route["action"])
            obs = info["obs"]
            if route["skill"] != prev_skill or (mode in ("smooth_rua_switch", "hard_switch_no_bl") and route["blending"]):
                sw_jumps.append(float(info["torque_diff"]))
            prev_skill = route["skill"]

            # 统计真实地形与技能匹配度
            expected_sk = "stairs" if (1.65 <= px <= 7.25) else "flat"
            correct_frames += int(route["skill"] == expected_sk)
            total_frames += 1

            max_x = max(max_x, float(info["x_pos"]))
            alive += 1
            # 严格判据：出桥 |y|>=2.45m 立即判坠崖跌倒！
            if info["fallen"] or abs(float(arena.data.qpos[1])) >= 2.45:
                fallen = True
                if abs(float(arena.data.qpos[1])) >= 2.45:
                    edge_falls += 1
                break

        if max_x >= 2.2:
            pass_p1 += 1
        if max_x >= 7.2:
            pass_stairs += 1
        if not fallen and max_x >= 7.2:
            pass_all += 1
        max_xs.append(max_x)
        surv_secs.append(alive * arena.control_dt)
        avg_switches.append(router.switch_count)
        max_switch_jumps.append(max(sw_jumps) if sw_jumps else 0.0)
        route_accs.append(100.0 * correct_frames / max(1, total_frames))

    return {
        "pass_flat1_pct": 100.0 * pass_p1 / num_trials,
        "pass_stairs_pct": 100.0 * pass_stairs / num_trials,
        "composite_cfr_pct": 100.0 * pass_all / num_trials,
        "edge_falls": edge_falls,
        "max_x_mean": float(np.mean(max_xs)),
        "survival_sec": float(np.mean(surv_secs)),
        "avg_switches": float(np.mean(avg_switches)),
        "route_acc_pct": float(np.mean(route_accs)),
        "switch_torque_jump": float(np.mean(max_switch_jumps)),
    }


def _agg(rows: list) -> dict:
    return {f"{k}_{s}": round(float(fn([r[k] for r in rows])), 3) for k in rows[0] for s, fn in (("mean", np.mean), ("std", np.std))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    modes = ["only_07_flat", "only_08_stairs", "hard_switch_no_bl", "smooth_rua_switch"]
    out = {}
    print("=" * 102)
    print(f"[07↔08↔07 复合热切换验证] 平地95N侧推 -> 6上+顶台+6下楼梯 -> 平地90N斜推 | {args.trials} Trials × {len(args.seeds)} Seeds")
    print("=" * 102)
    for m in modes:
        res = [run_mode(m, seed=s, num_trials=args.trials) for s in args.seeds]
        a = _agg(res)
        out[m] = a
        print(
            f"  [{m:18s}] CompCFR={a['composite_cfr_pct_mean']:5.1f}±{a['composite_cfr_pct_std']:4.1f}% | "
            f"P1(FlatPush)={a['pass_flat1_pct_mean']:5.1f}% | P2(Stairs)={a['pass_stairs_pct_mean']:5.1f}% | "
            f"EdgeFall={a['edge_falls_mean']:.1f} | Sw={a['avg_switches_mean']:.1f} | Acc={a['route_acc_pct_mean']:4.1f}% | "
            f"SwTauJump={a['switch_torque_jump_mean']:5.1f} | MaxX={a['max_x_mean_mean']:.2f}m"
        )

    out_p = os.path.join(ALGO_DIR, "composite_switch_summary.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n✓ 复合热切换验证结果已保存: {out_p}")


if __name__ == "__main__":
    main()
