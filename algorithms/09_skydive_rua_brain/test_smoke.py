"""09_skydive_rua_brain Stage 1 冒烟测试：校验双 ONNX 热切、异步延迟队列与看门狗兜底。"""
import os
import sys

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
from visual_centerline_brain import VisualCenterlineBrain, parse_natural_language_cmd  # noqa: E402


def main():
    # 1. 异步延迟队列 + 看门狗检查
    bus = AsyncCommandBus(latency_sec=0.20, watchdog_timeout_sec=0.45, safe_vx=0.58)
    bus.reset(sim_time=0.0, init_vx=0.60)
    bus.publish(sim_time=0.0, vx=0.75, wz=0.25, skill="stairs", source="external_rua")
    p_early = bus.poll(0.05)
    assert p_early["skill_req"] == "auto", f"未到延迟交付时间不应提前生效: {p_early}"
    p_ready = bus.poll(0.22)
    assert p_ready["skill_req"] == "stairs", f"延迟到达后应生效: {p_ready}"
    p_stale = bus.poll(0.80)
    assert p_stale["is_stale"] and p_stale["source"] == "watchdog", f"超时未触发看门狗: {p_stale}"

    # 2. 自然语言指令解析检查
    nl = parse_natural_language_cmd("快点上楼梯往左纠偏", cur_vx=0.60)
    assert nl["skill"] == "stairs" and nl["wz"] > 0 and nl["vx"] > 0.60

    # 3. 双技能 ONNX 路由器与 MuJoCo 20 步闭环切换检查
    router = DualSkillRouter(blend_steps=6)
    arena = MuJoCoParkourArena(track="stairs", gait_period=0.6, action_scale=0.25, use_cpp_guard=True)
    brain = VisualCenterlineBrain(brain_hz=5.0)
    obs = arena.rebuild_track(rng=np.random.default_rng(42), step_height=0.11)
    assert obs.shape == (212,)

    seen_skills = set()
    for st in range(25):
        t = st * arena.control_dt
        req = "flat" if st < 10 else "stairs"
        dec = brain.maybe_decide(t, float(arena.data.qpos[1]), 0.0, obs)
        if dec:
            dec["skill"] = req
            bus.publish(t, **dec, override_latency_sec=0.0)
        act_cmd = bus.poll(t)
        arena.cmd_vel = np.array([act_cmd["vx"], act_cmd["vy"], act_cmd["wz"]], dtype=np.float32)
        route = router.compute_action(obs, skill_req=req)
        assert np.all(np.isfinite(route["action"]))
        seen_skills.add(route["skill"])
        obs = arena.step(route["action"])["obs"]

    assert seen_skills == {"flat", "stairs"}, f"未完成双技能切换: {seen_skills}"
    print(f"[PASS] 09_skydive_rua_brain Stage 1 冒烟全部通过 (switch_count={router.switch_count}, watchdog={bus.watchdog_triggers})")


if __name__ == "__main__":
    main()
