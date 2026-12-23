#include "safety_guard.hpp"

#include <algorithm>
#include <cmath>

namespace biped_guard {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline bool IsFiniteArray(const double* ptr, int n) {
    if (ptr == nullptr) return false;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

inline double Clamp(double val, double lo, double hi) {
    return std::max(lo, std::min(val, hi));
}

}  // namespace

SafetyGuardConfig SafetyGuardConfig::UnitreeG1Default() {
    SafetyGuardConfig cfg;
    cfg.default_pos = {
        -0.10, 0.00, 0.00, 0.30, -0.20, 0.00,
        -0.10, 0.00, 0.00, 0.30, -0.20, 0.00,
    };
    // 对齐 g1_12dof.xml 硬限位并留出内缩安全余量（ankle_roll 留 0.02 rad，其余留 0.05 rad）
    cfg.soft_pos_min = {
        -2.4807, -0.4736, -2.7076, -0.0373, -0.8227, -0.2418,
        -2.4807, -2.9171, -2.7076, -0.0373, -0.8227, -0.2418,
    };
    cfg.soft_pos_max = {
        2.8298, 2.9171, 2.7076, 2.8298, 0.4736, 0.2418,
        2.8298, 0.4736, 2.7076, 2.8298, 0.4736, 0.2418,
    };
    cfg.torque_limit = {
        88.0, 139.0, 88.0, 139.0, 50.0, 50.0,
        88.0, 139.0, 88.0, 139.0, 50.0, 50.0,
    };
    cfg.kp = {
        150.0, 150.0, 150.0, 200.0, 40.0, 40.0,
        150.0, 150.0, 150.0, 200.0, 40.0, 40.0,
    };
    cfg.kd = {
        4.0, 4.0, 4.0, 5.0, 2.0, 2.0,
        4.0, 4.0, 4.0, 5.0, 2.0, 2.0,
    };
    cfg.estop_damping_kd = {
        8.0, 8.0, 6.0, 10.0, 4.0, 4.0,
        8.0, 8.0, 6.0, 10.0, 4.0, 4.0,
    };
    cfg.action_scale = 0.25;
    cfg.max_delta_q_per_step = 0.90;
    cfg.tilt_estop_rad = 58.0 * kPi / 180.0;
    cfg.torque_safety_ratio = 0.96;
    cfg.latch_estop = true;
    return cfg;
}

SafetyGuard::SafetyGuard(const SafetyGuardConfig& cfg) : cfg_(cfg) {
    Reset();
}

void SafetyGuard::Reset() {
    prev_q_des_ = cfg_.default_pos;
    has_prev_step_ = false;
    estop_latched_ = false;
    stats_ = SafetyGuardStats{};
}

SafetyStepOutput SafetyGuard::FilterControlStep(
    const double* raw_action_12,
    const double* q_12,
    const double* dq_12,
    const double* proj_gravity_3) {
    SafetyStepOutput out;
    stats_.total_steps += 1;

    // 1. NaN / Inf 输入哨兵检查
    const bool valid_inputs = IsFiniteArray(raw_action_12, kNumJoints) &&
                              IsFiniteArray(q_12, kNumJoints) &&
                              IsFiniteArray(dq_12, kNumJoints) &&
                              IsFiniteArray(proj_gravity_3, 3);
    if (!valid_inputs) {
        out.flags |= kFlagNanSanitized | kFlagEstopActive;
        out.estop_active = true;
        out.tilt_rad = kPi;
        estop_latched_ = true;
        stats_.nan_sanitize_events += 1;
        stats_.estop_steps += 1;
        for (int i = 0; i < kNumJoints; ++i) {
            const double q_safe = (q_12 != nullptr && std::isfinite(q_12[i])) ? q_12[i] : cfg_.default_pos[i];
            const double dq_safe = (dq_12 != nullptr && std::isfinite(dq_12[i])) ? dq_12[i] : 0.0;
            out.safe_q_des[i] = q_safe;
            out.safe_action[i] = 0.0;
            const double max_tau = cfg_.torque_limit[i] * cfg_.torque_safety_ratio;
            out.safe_torque_preview[i] = Clamp(-cfg_.estop_damping_kd[i] * dq_safe, -max_tau, max_tau);
        }
        return out;
    }

    // 2. 姿态倾角急停检查 (投影重力 z 分量正常站立为 -1.0)
    const double cos_tilt = Clamp(-proj_gravity_3[2], -1.0, 1.0);
    out.tilt_rad = std::acos(cos_tilt);
    const bool tilt_exceeded = (out.tilt_rad > cfg_.tilt_estop_rad);
    if (tilt_exceeded) {
        estop_latched_ = true;
    }
    const bool estop_now = cfg_.latch_estop ? estop_latched_ : tilt_exceeded;

    if (estop_now) {
        out.flags |= kFlagEstopActive;
        out.estop_active = true;
        stats_.estop_steps += 1;
        for (int i = 0; i < kNumJoints; ++i) {
            // 急停状态下锁定当前位置为虚拟目标并只施加柔和阻尼卸力
            out.safe_q_des[i] = q_12[i];
            out.safe_action[i] = (q_12[i] - cfg_.default_pos[i]) / std::max(cfg_.action_scale, 1e-6);
            prev_q_des_[i] = q_12[i];
        }
        bool clamped = false;
        ComputeSafeSubstepTorques(
            out.safe_q_des.data(), q_12, dq_12, true, out.safe_torque_preview.data(), &clamped);
        if (clamped) {
            out.flags |= kFlagTorqueClamped;
            stats_.torque_clamp_events += 1;
        }
        has_prev_step_ = true;
        return out;
    }

    // 3. 软限位包络 + 步间斜坡速率限幅
    bool any_soft_clamped = false;
    bool any_rate_limited = false;
    const double inv_scale = 1.0 / std::max(cfg_.action_scale, 1e-6);

    for (int i = 0; i < kNumJoints; ++i) {
        const double act_clipped = Clamp(raw_action_12[i], -10.0, 10.0);
        double q_des = cfg_.default_pos[i] + cfg_.action_scale * act_clipped;

        const double q_meas = q_12[i];

        // 位置感知软限位屏障 (Control Barrier)：
        // 1) 当实测关节角接近或超出软限位时，阻止目标角继续向危险限位方向外推；
        // 2) 关节在中位安全区内时允许适量虚拟偏移产生 PD 纠偏力矩，同时对极端发散目标(+0.6 rad外)硬钳位。
        double q_bar = Clamp(q_des, cfg_.soft_pos_min[i] - 0.60, cfg_.soft_pos_max[i] + 0.60);
        if (q_meas >= cfg_.soft_pos_max[i] && q_bar > cfg_.soft_pos_max[i]) {
            q_bar = cfg_.soft_pos_max[i];
        } else if (q_meas <= cfg_.soft_pos_min[i] && q_bar < cfg_.soft_pos_min[i]) {
            q_bar = cfg_.soft_pos_min[i];
        }
        if (std::abs(q_bar - q_des) > 1e-9) {
            any_soft_clamped = true;
        }
        q_des = q_bar;

        // 步间速率斜坡限幅 (首步跳过以允许从默认站姿平滑过渡)
        if (has_prev_step_ && cfg_.max_delta_q_per_step > 0.0) {
            const double dq_cmd = q_des - prev_q_des_[i];
            if (std::abs(dq_cmd) > cfg_.max_delta_q_per_step) {
                q_des = prev_q_des_[i] + Clamp(dq_cmd, -cfg_.max_delta_q_per_step, cfg_.max_delta_q_per_step);
                any_rate_limited = true;
            }
        }

        out.safe_q_des[i] = q_des;
        out.safe_action[i] = (q_des - cfg_.default_pos[i]) * inv_scale;
        prev_q_des_[i] = q_des;
    }

    has_prev_step_ = true;

    if (any_soft_clamped) {
        out.flags |= kFlagSoftLimitClamped;
        stats_.soft_limit_events += 1;
    }
    if (any_rate_limited) {
        out.flags |= kFlagRateLimited;
        stats_.rate_limit_events += 1;
    }

    // 4. 力矩包络预检与预览
    bool torque_clamped = false;
    ComputeSafeSubstepTorques(
        out.safe_q_des.data(), q_12, dq_12, false, out.safe_torque_preview.data(), &torque_clamped);
    if (torque_clamped) {
        out.flags |= kFlagTorqueClamped;
        stats_.torque_clamp_events += 1;
    }

    return out;
}

void SafetyGuard::ComputeSafeSubstepTorques(
    const double* safe_q_des_12,
    const double* q_12,
    const double* dq_12,
    bool estop_active,
    double* out_tau_12,
    bool* out_clamped) const {
    bool clamped_any = false;
    const double ratio = Clamp(cfg_.torque_safety_ratio, 0.1, 1.0);

    for (int i = 0; i < kNumJoints; ++i) {
        const double q = std::isfinite(q_12[i]) ? q_12[i] : cfg_.default_pos[i];
        const double dq = std::isfinite(dq_12[i]) ? dq_12[i] : 0.0;
        const double q_des = std::isfinite(safe_q_des_12[i]) ? safe_q_des_12[i] : q;

        double tau = 0.0;
        if (estop_active) {
            tau = -cfg_.estop_damping_kd[i] * dq;
        } else {
            tau = cfg_.kp[i] * (q_des - q) - cfg_.kd[i] * dq;
        }

        const double max_tau = cfg_.torque_limit[i] * ratio;
        const double tau_clamped = Clamp(tau, -max_tau, max_tau);
        if (std::abs(tau_clamped - tau) > 1e-9) {
            clamped_any = true;
        }
        out_tau_12[i] = tau_clamped;
    }

    if (out_clamped != nullptr) {
        *out_clamped = clamped_any;
    }
}

}  // namespace biped_guard

extern "C" {

void* bsg_create_g1_default(
    double action_scale,
    double max_delta_q_per_step,
    double tilt_estop_deg,
    double torque_safety_ratio,
    int latch_estop) {
    auto cfg = biped_guard::SafetyGuardConfig::UnitreeG1Default();
    if (action_scale > 0.0) cfg.action_scale = action_scale;
    if (max_delta_q_per_step >= 0.0) cfg.max_delta_q_per_step = max_delta_q_per_step;
    if (tilt_estop_deg > 0.0) cfg.tilt_estop_rad = tilt_estop_deg * 3.14159265358979323846 / 180.0;
    if (torque_safety_ratio > 0.0 && torque_safety_ratio <= 1.0) cfg.torque_safety_ratio = torque_safety_ratio;
    cfg.latch_estop = (latch_estop != 0);
    return new biped_guard::SafetyGuard(cfg);
}

void bsg_destroy(void* handle) {
    if (handle != nullptr) {
        delete static_cast<biped_guard::SafetyGuard*>(handle);
    }
}

void bsg_reset(void* handle) {
    if (handle != nullptr) {
        static_cast<biped_guard::SafetyGuard*>(handle)->Reset();
    }
}

void bsg_set_pd_gains(void* handle, const double* kp_12, const double* kd_12) {
    if (handle == nullptr || kp_12 == nullptr || kd_12 == nullptr) return;
    auto* guard = static_cast<biped_guard::SafetyGuard*>(handle);
    // 通过安全访问器更新（仅用于实时考场测量参数同步）
    auto& cfg = const_cast<biped_guard::SafetyGuardConfig&>(guard->config());
    for (int i = 0; i < biped_guard::kNumJoints; ++i) {
        if (std::isfinite(kp_12[i]) && kp_12[i] >= 0.0) cfg.kp[i] = kp_12[i];
        if (std::isfinite(kd_12[i]) && kd_12[i] >= 0.0) cfg.kd[i] = kd_12[i];
    }
}

uint32_t bsg_filter_step(
    void* handle,
    const double* raw_action_12,
    const double* q_12,
    const double* dq_12,
    const double* proj_gravity_3,
    double* out_safe_action_12,
    double* out_safe_q_des_12,
    double* out_tilt_rad,
    int* out_estop_active) {
    if (handle == nullptr) return 0u;
    auto* guard = static_cast<biped_guard::SafetyGuard*>(handle);
    auto out = guard->FilterControlStep(raw_action_12, q_12, dq_12, proj_gravity_3);
    if (out_safe_action_12 != nullptr) {
        std::copy(out.safe_action.begin(), out.safe_action.end(), out_safe_action_12);
    }
    if (out_safe_q_des_12 != nullptr) {
        std::copy(out.safe_q_des.begin(), out.safe_q_des.end(), out_safe_q_des_12);
    }
    if (out_tilt_rad != nullptr) {
        *out_tilt_rad = out.tilt_rad;
    }
    if (out_estop_active != nullptr) {
        *out_estop_active = out.estop_active ? 1 : 0;
    }
    return out.flags;
}

int bsg_filter_substep_torques(
    void* handle,
    const double* safe_q_des_12,
    const double* q_12,
    const double* dq_12,
    int estop_active,
    double* out_tau_12) {
    if (handle == nullptr || safe_q_des_12 == nullptr || q_12 == nullptr || dq_12 == nullptr || out_tau_12 == nullptr) {
        return 0;
    }
    auto* guard = static_cast<biped_guard::SafetyGuard*>(handle);
    bool clamped = false;
    guard->ComputeSafeSubstepTorques(safe_q_des_12, q_12, dq_12, estop_active != 0, out_tau_12, &clamped);
    return clamped ? 1 : 0;
}

void bsg_get_stats(
    void* handle,
    uint64_t* out_total_steps,
    uint64_t* out_estop_steps,
    uint64_t* out_soft_limit_events,
    uint64_t* out_rate_limit_events,
    uint64_t* out_torque_clamp_events,
    uint64_t* out_nan_sanitize_events) {
    if (handle == nullptr) return;
    const auto& s = static_cast<biped_guard::SafetyGuard*>(handle)->stats();
    if (out_total_steps) *out_total_steps = s.total_steps;
    if (out_estop_steps) *out_estop_steps = s.estop_steps;
    if (out_soft_limit_events) *out_soft_limit_events = s.soft_limit_events;
    if (out_rate_limit_events) *out_rate_limit_events = s.rate_limit_events;
    if (out_torque_clamp_events) *out_torque_clamp_events = s.torque_clamp_events;
    if (out_nan_sanitize_events) *out_nan_sanitize_events = s.nan_sanitize_events;
}

}  // extern "C"
