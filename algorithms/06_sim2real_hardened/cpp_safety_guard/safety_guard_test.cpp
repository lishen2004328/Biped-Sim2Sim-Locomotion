#include "safety_guard.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

using namespace biped_guard;

int main() {
    auto cfg = SafetyGuardConfig::UnitreeG1Default();
    SafetyGuard guard(cfg);

    // 1. 正常站立与平缓步态指令：零误触发，指令透传
    std::array<double, kNumJoints> q = cfg.default_pos;
    std::array<double, kNumJoints> dq{};
    std::array<double, 3> grav_upright = {0.0, 0.0, -1.0};
    std::array<double, kNumJoints> act_normal = {0.2, 0.0, 0.0, 0.4, -0.2, 0.0, -0.1, 0.0, 0.0, 0.2, -0.1, 0.0};

    auto out1 = guard.FilterControlStep(act_normal.data(), q.data(), dq.data(), grav_upright.data());
    assert(!out1.estop_active);
    assert((out1.flags & kFlagSoftLimitClamped) == 0);
    assert((out1.flags & kFlagRateLimited) == 0);
    assert(std::abs(out1.safe_q_des[0] - (cfg.default_pos[0] + 0.25 * 0.2)) < 1e-9);

    // 2. 步间斜坡速率限幅：大幅突变 action=8.0 -> 目标变化 2.0 rad 必须被夹到 max_delta_q_per_step (0.45 rad)
    std::array<double, kNumJoints> act_spike = act_normal;
    act_spike[3] = 8.0;  // knee 大幅跳变
    auto out2 = guard.FilterControlStep(act_spike.data(), q.data(), dq.data(), grav_upright.data());
    assert(!out2.estop_active);
    assert((out2.flags & kFlagRateLimited) != 0);
    assert(std::abs((out2.safe_q_des[3] - out1.safe_q_des[3]) - cfg.max_delta_q_per_step) < 1e-9);

    // 3. 位置感知软限位屏障保护：当实际关节已触及软限位时，阻止继续外推；中位安全区内允许适度 PD 偏置力矩
    guard.Reset();
    std::array<double, kNumJoints> q_at_limit = cfg.default_pos;
    q_at_limit[5] = cfg.soft_pos_max[5] + 0.01;
    q_at_limit[11] = cfg.soft_pos_min[11] - 0.01;
    std::array<double, kNumJoints> act_oob{};
    act_oob[5] = 4.0;   // q_des = 1.0 > soft_pos_max
    act_oob[11] = -4.0; // q_des = -1.0 < soft_pos_min
    auto out3 = guard.FilterControlStep(act_oob.data(), q_at_limit.data(), dq.data(), grav_upright.data());
    assert((out3.flags & kFlagSoftLimitClamped) != 0);
    assert(std::abs(out3.safe_q_des[5] - cfg.soft_pos_max[5]) < 1e-9);
    assert(std::abs(out3.safe_q_des[11] - cfg.soft_pos_min[11]) < 1e-9);

    // 4. 力矩饱和包络：当误差过大且允许斜坡到达目标时，preview/substep 力矩严格不超 torque_limit * 0.96
    std::array<double, kNumJoints> q_far = cfg.default_pos;
    q_far[4] = -0.7;  // ankle_pitch 离目标差 > 1.0 rad -> kp=40 理论会爆，不过 40*1.1 = 44 < 48；改用 hip_pitch(idx=0, kp=150)
    q_far[0] = -2.0;  // 理论 tau = 150 * 1.9 = 285 Nm >> 88*0.96=84.48 Nm
    std::array<double, kNumJoints> tau_sub{};
    bool clamped = false;
    guard.ComputeSafeSubstepTorques(cfg.default_pos.data(), q_far.data(), dq.data(), false, tau_sub.data(), &clamped);
    assert(clamped);
    assert(std::abs(tau_sub[0] - 88.0 * 0.96) < 1e-6);

    // 5. 姿态倾角 >50 deg 急停卸力 + 锁存保护
    std::array<double, 3> grav_tilted = {0.866, 0.0, -0.5};  // 60 deg 倾斜
    std::array<double, kNumJoints> dq_fast{};
    dq_fast[0] = 3.0;
    auto out5 = guard.FilterControlStep(act_normal.data(), q.data(), dq_fast.data(), grav_tilted.data());
    assert(out5.estop_active);
    assert((out5.flags & kFlagEstopActive) != 0);
    assert(out5.safe_torque_preview[0] < 0.0);  // 纯阻尼反向抑制角速度
    // 验证锁存：即使重力恢复竖直，未 Reset 前仍保持 estop_active
    auto out5b = guard.FilterControlStep(act_normal.data(), q.data(), dq_fast.data(), grav_upright.data());
    assert(out5b.estop_active);

    // 6. NaN 观测注入保护：立即拦截并清零安全处理
    guard.Reset();
    std::array<double, kNumJoints> act_nan = act_normal;
    act_nan[2] = std::numeric_limits<double>::quiet_NaN();
    auto out6 = guard.FilterControlStep(act_nan.data(), q.data(), dq.data(), grav_upright.data());
    assert((out6.flags & kFlagNanSanitized) != 0);
    assert(out6.estop_active);
    for (int i = 0; i < kNumJoints; ++i) {
        assert(std::isfinite(out6.safe_action[i]));
        assert(std::isfinite(out6.safe_torque_preview[i]));
    }

    std::cout << "[PASS] C++ SafetyGuard 全部 6 项单元测试通过 (normal / rate_limit / soft_limit / torque_envelope / tilt_estop_latch / nan_guard)" << std::endl;
    return 0;
}
