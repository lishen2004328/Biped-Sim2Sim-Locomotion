#pragma once

#include <array>
#include <cstdint>

namespace biped_guard {

constexpr int kNumJoints = 12;

// 拦截位掩码定义
enum GuardFlag : uint32_t {
    kFlagNone = 0u,
    kFlagNanSanitized = 1u << 0,
    kFlagEstopActive = 1u << 1,
    kFlagSoftLimitClamped = 1u << 2,
    kFlagRateLimited = 1u << 3,
    kFlagTorqueClamped = 1u << 4,
};

struct SafetyGuardConfig {
    std::array<double, kNumJoints> default_pos{};
    std::array<double, kNumJoints> soft_pos_min{};
    std::array<double, kNumJoints> soft_pos_max{};
    std::array<double, kNumJoints> torque_limit{};
    std::array<double, kNumJoints> kp{};
    std::array<double, kNumJoints> kd{};
    std::array<double, kNumJoints> estop_damping_kd{};

    double action_scale = 0.25;
    double max_delta_q_per_step = 0.45;     // 单控步(20ms)最大允许关节目标角跳变 (rad)
    double tilt_estop_rad = 0.8726646;      // 50 deg 倾角急停阈值 (rad)
    double torque_safety_ratio = 0.96;      // 安全包络比例 (留 4% 硬件裕度)
    bool latch_estop = true;                // 触发急停后是否锁存直至 reset()

    static SafetyGuardConfig UnitreeG1Default();
};

struct SafetyStepOutput {
    std::array<double, kNumJoints> safe_action{};
    std::array<double, kNumJoints> safe_q_des{};
    std::array<double, kNumJoints> safe_torque_preview{};
    double tilt_rad = 0.0;
    uint32_t flags = kFlagNone;
    bool estop_active = false;
};

struct SafetyGuardStats {
    uint64_t total_steps = 0;
    uint64_t estop_steps = 0;
    uint64_t soft_limit_events = 0;
    uint64_t rate_limit_events = 0;
    uint64_t torque_clamp_events = 0;
    uint64_t nan_sanitize_events = 0;
};

class SafetyGuard {
public:
    explicit SafetyGuard(const SafetyGuardConfig& cfg = SafetyGuardConfig::UnitreeG1Default());

    void Reset();

    // 控制周期入口：输入原始策略 action(12), 关节位置/速度(12), 机体投影重力(3)
    SafetyStepOutput FilterControlStep(
        const double* raw_action_12,
        const double* q_12,
        const double* dq_12,
        const double* proj_gravity_3);

    // 亚步物理执行入口：对给定 safe_q_des 进行当前 PD 力矩计算与安全包络截断
    void ComputeSafeSubstepTorques(
        const double* safe_q_des_12,
        const double* q_12,
        const double* dq_12,
        bool estop_active,
        double* out_tau_12,
        bool* out_clamped = nullptr) const;

    const SafetyGuardConfig& config() const { return cfg_; }
    const SafetyGuardStats& stats() const { return stats_; }
    bool estop_latched() const { return estop_latched_; }

private:
    SafetyGuardConfig cfg_;
    SafetyGuardStats stats_{};
    std::array<double, kNumJoints> prev_q_des_{};
    bool has_prev_step_ = false;
    bool estop_latched_ = false;
};

}  // namespace biped_guard

extern "C" {

void* bsg_create_g1_default(
    double action_scale,
    double max_delta_q_per_step,
    double tilt_estop_deg,
    double torque_safety_ratio,
    int latch_estop);

void bsg_destroy(void* handle);
void bsg_reset(void* handle);

// 设置运行时实测 PD 增益（可用于在域随机化考场下同步保护环力矩预测模型）
void bsg_set_pd_gains(void* handle, const double* kp_12, const double* kd_12);

// 执行 20ms 控制步滤波，返回位掩码 flags
uint32_t bsg_filter_step(
    void* handle,
    const double* raw_action_12,
    const double* q_12,
    const double* dq_12,
    const double* proj_gravity_3,
    double* out_safe_action_12,
    double* out_safe_q_des_12,
    double* out_tilt_rad,
    int* out_estop_active);

// 执行 2.5ms/5ms 亚步力矩安全包络截断，返回是否发生力矩裁剪(1/0)
int bsg_filter_substep_torques(
    void* handle,
    const double* safe_q_des_12,
    const double* q_12,
    const double* dq_12,
    int estop_active,
    double* out_tau_12);

void bsg_get_stats(
    void* handle,
    uint64_t* out_total_steps,
    uint64_t* out_estop_steps,
    uint64_t* out_soft_limit_events,
    uint64_t* out_rate_limit_events,
    uint64_t* out_torque_clamp_events,
    uint64_t* out_nan_sanitize_events);

}  // extern "C"
