"""
10_parkour_sym_v2 与旧 08 (run_parkour_asym_1500) 同口径公平体检与复合热切换盲测：
  1. 纯平地直走 (6s, wz=0) + 左右腿动作对称性对比；
  2. 纯平地左右转指令跟踪率 (wz=±0.40 / ±0.80 rad/s, 4s)；
  3. 纯楼梯直走 (10s, step_h=0.095, 无推力无大脑)；
  4. 复合多段热切换盲测 (平地95N横推 -> 6上/下高楼梯 -> 平地90N斜推, 严格 |y|>=2.45m)。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ALGO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(ALGO_DIR))
PARKOUR_DIR = os.path.join(ROOT_DIR, "algorithms", "08_extreme_terrain_parkour")
RUA_DIR = os.path.join(ROOT_DIR, "algorithms", "09_skydive_rua_brain")
for p in (ROOT_DIR, PARKOUR_DIR, RUA_DIR, ALGO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from async_command_bus import AsyncCommandBus  # noqa: E402
from eval_skill_switch_arena import CompositeSwitchArena, _yaw  # noqa: E402
from skill_router import DualSkillRouter  # noqa: E402
from visual_centerline_brain import VisualCenterlineBrain  # noqa: E402

OLD_08_ONNX = os.path.join(PARKOUR_DIR, "runs", "run_parkour_asym_1500", "checkpoints", "g1_parkour_asym_ppo.onnx")
NEW_10_ONNX = os.path.join(ALGO_DIR, "runs", "run_parkour_sym_v2_1500", "checkpoints", "g1_parkour_sym_v2.onnx")


def test_kinematics(label: str, stairs_onnx: str, step_h: float, vx: float, wz: float, steps: int = 300):
    arena = CompositeSwitchArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    obs = arena.rebuild_composite(step_h, 0.92, 0.0, np.array([vx, 0.0, wz], dtype=np.float32), delay_substeps=5)
    router = DualSkillRouter(stairs_onnx=stairs_onnx, blend_steps=1)
    router.reset("stairs")
    act_wzs, acts = [], []
    fallen = False
    for st in range(steps):
        arena.cmd_vel = np.array([vx, 0.0, wz], dtype=np.float32)
        act = router.compute_action(obs, skill_req="stairs")["action"]
        acts.append(act.copy())
        info = arena.step(act)
        obs = info["obs"]
        if st >= 50:
            act_wzs.append(float(arena.data.qvel[5]))
        if info["fallen"]:
            fallen = True
            break
    px, py = float(arena.data.qpos[0]), float(arena.data.qpos[1])
    yaw_d = math.degrees(_yaw(arena.data.qpos[3:7]))
    mean_wz = float(np.mean(act_wzs)) if act_wzs else 0.0
    acts_arr = np.asarray(acts)
    sym_str = ""
    if wz == 0.0 and step_h == 0.0:
        sym_str = (
            f" | L/R髋偏航={acts_arr[:,2].mean():+.3f}/{acts_arr[:,8].mean():+.3f}"
            f" | L/R踝俯仰={acts_arr[:,4].mean():+.3f}/{acts_arr[:,10].mean():+.3f}"
        )
    print(f"  [{label:24s}] fallen={str(fallen):5s} | X={px:5.2f}m | Y={py:+6.2f}m | yaw={yaw_d:+6.1f}° | cmd_wz={wz:+.2f}→act={mean_wz:+.3f}{sym_str}")
    return {"fallen": fallen, "x": px, "y": py, "yaw_deg": yaw_d, "mean_act_wz": mean_wz}


def eval_composite(stairs_onnx: str, mode: str, seed: int, num_trials: int = 20, horizon: int = 680):
    arena = CompositeSwitchArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True, d435i_offset_x=0.55)
    router = DualSkillRouter(stairs_onnx=stairs_onnx, blend_steps=15, slope_enter_thresh=0.050, slope_exit_thresh=0.025, hysteresis_steps=10)
    bus = AsyncCommandBus(latency_sec=0.12, watchdog_timeout_sec=0.60, enable_watchdog=True)
    brain = VisualCenterlineBrain(brain_hz=5.0, k_y=0.22, k_yaw=1.00, max_wz=0.38, y_deadzone=0.10, max_target_yaw_deg=20.0)
    rng = np.random.default_rng(seed)

    pass_p1, pass_p2, pass_all, edge_falls = 0, 0, 0, 0
    sw_yaws, max_xs, max_yaws = [], [], []
    for _ in range(num_trials):
        step_h = float(rng.uniform(0.08, 0.11))
        fric = float(rng.uniform(0.75, 1.10))
        payload = float(rng.uniform(-0.3, 1.0))
        base_vx = float(rng.uniform(0.60, 0.72))
        delay = int(rng.integers(4, 7))
        obs = arena.rebuild_composite(step_h, fric, payload, np.array([base_vx, 0.0, 0.0], dtype=np.float32), delay_substeps=delay)
        router.reset(initial_skill="stairs" if mode == "only_stairs" else "flat")
        brain.target_vx = base_vx
        brain.reset()
        bus.safe_vx = base_vx
        bus.reset(sim_time=0.0, init_vx=base_vx)

        push1_done, push2_done = False, False
        push_until, push_vec = -1.0, np.zeros(3)
        fallen = False
        max_x = 0.0
        max_abs_yaw = 0.0
        gate_start_t = None
        sw_rec = False

        for st in range(horizon):
            t = st * arena.control_dt
            px, py = float(arena.data.qpos[0]), float(arena.data.qpos[1])
            yaw_r = _yaw(arena.data.qpos[3:7])
            yaw_d = math.degrees(yaw_r)
            max_abs_yaw = max(max_abs_yaw, abs(yaw_d))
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

            if mode == "only_stairs":
                skill_req = "stairs"
                arena.cmd_vel = np.array([base_vx, 0.0, 0.0], dtype=np.float32)
            elif mode == "switch_no_gate":
                dec = brain.maybe_decide(t, py, yaw_r, obs, topdown_rgb=None, enabled=True)
                if dec is not None:
                    bus.publish(t, **dec)
                active = bus.poll(t)
                arena.cmd_vel = np.array([active["vx"], active["vy"], active["wz"]], dtype=np.float32)
                skill_req = active["skill_req"]
            else:
                scan_24 = obs[188:212]
                rough = float(max(np.std(scan_24), 0.35 * (np.max(scan_24) - np.min(scan_24))))
                holding = False
                if router.active_skill == "flat" and rough >= 0.0425 and px < 3.0 and abs(yaw_d) > 6.0 and rough < 0.095:
                    if gate_start_t is None:
                        gate_start_t = t
                    if (t - gate_start_t) < 2.0:
                        holding = True
                else:
                    gate_start_t = None
                if holding:
                    wz_g = float(np.clip(2.20 * (0.0 - yaw_r), -0.60, 0.60))
                    arena.cmd_vel = np.array([0.05, 0.0, wz_g], dtype=np.float32)
                    skill_req = "flat"
                else:
                    dec = brain.maybe_decide(t, py, yaw_r, obs, topdown_rgb=None, enabled=True)
                    if dec is not None:
                        bus.publish(t, **dec)
                    active = bus.poll(t)
                    arena.cmd_vel = np.array([active["vx"], active["vy"], active["wz"]], dtype=np.float32)
                    skill_req = active["skill_req"]

            prev_sk = router.active_skill
            route = router.compute_action(obs, skill_req=skill_req)
            if not sw_rec and prev_sk == "flat" and route["skill"] == "stairs":
                sw_rec = True
                sw_yaws.append(abs(yaw_d))
            info = arena.step(route["action"])
            obs = info["obs"]
            max_x = max(max_x, float(info["x_pos"]))
            if info["fallen"] or abs(float(arena.data.qpos[1])) >= 2.45:
                fallen = True
                if abs(float(arena.data.qpos[1])) >= 2.45:
                    edge_falls += 1
                break
        if max_x >= 2.2:
            pass_p1 += 1
        if max_x >= 7.2:
            pass_p2 += 1
        if not fallen and max_x >= 7.2:
            pass_all += 1
        max_xs.append(max_x)
        max_yaws.append(max_abs_yaw)
    return {
        "cfr": 100.0 * pass_all / num_trials,
        "p1": 100.0 * pass_p1 / num_trials,
        "p2": 100.0 * pass_p2 / num_trials,
        "edge": edge_falls,
        "sw_yaw": float(np.mean(sw_yaws)) if sw_yaws else 0.0,
        "max_yaw": float(np.mean(max_yaws)),
        "max_x": float(np.mean(max_xs)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    print("=" * 98)
    print("[1] 纯平地对称性、直走与左右转响应体检（旧 08 vs 新 10 对称版 v2）")
    print("=" * 98)
    kin = {}
    for tag, onnx in (("旧08", OLD_08_ONNX), ("新10_sym", NEW_10_ONNX)):
        kin[tag] = {
            "flat_straight": test_kinematics(f"{tag}_平地直走(6s)", onnx, 0.0, 0.65, 0.0, steps=300),
            "stairs_straight": test_kinematics(f"{tag}_楼梯直走(10s)", onnx, 0.095, 0.65, 0.0, steps=500),
            "left_04": test_kinematics(f"{tag}_左转(wz=+0.40)", onnx, 0.0, 0.65, +0.40, steps=200),
            "right_04": test_kinematics(f"{tag}_右转(wz=-0.40)", onnx, 0.0, 0.65, -0.40, steps=200),
            "left_08": test_kinematics(f"{tag}_左转(wz=+0.80)", onnx, 0.0, 0.65, +0.80, steps=200),
            "right_08": test_kinematics(f"{tag}_右转(wz=-0.80)", onnx, 0.0, 0.65, -0.80, steps=200),
        }

    print("\n" + "=" * 98)
    print(f"[2] 复合多段热切换盲测 ({args.trials} Trials × {len(args.seeds)} Seeds, 严格 |y|>=2.45m)")
    print("=" * 98)
    summary = {"kinematics": kin, "composite": {}}
    cases = [
        ("old08_only", OLD_08_ONNX, "only_stairs"),
        ("new10_only", NEW_10_ONNX, "only_stairs"),
        ("new10_09_no_gate", NEW_10_ONNX, "switch_no_gate"),
        ("new10_09_yaw_gate", NEW_10_ONNX, "switch_gate"),
    ]
    for label, onnx, mode in cases:
        rows = [eval_composite(onnx, mode, s, num_trials=args.trials) for s in args.seeds]
        agg = {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}
        agg["cfr_std"] = round(float(np.std([r["cfr"] for r in rows])), 2)
        summary["composite"][label] = agg
        print(
            f"  [{label:20s}] CompCFR={agg['cfr']:5.1f}±{agg['cfr_std']:4.1f}% | "
            f"P1={agg['p1']:5.1f}% | P2={agg['p2']:5.1f}% | Edge={agg['edge']:3.1f} | "
            f"入楼|yaw|={agg['sw_yaw']:4.1f}° | 最大|yaw|={agg['max_yaw']:4.1f}° | MaxX={agg['max_x']:.2f}m"
        )

    out_p = os.path.join(ALGO_DIR, "eval_sym_v2_summary.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[完成] 结果已保存: {out_p}")


if __name__ == "__main__":
    main()
