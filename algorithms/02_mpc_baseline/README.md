# 02_mpc_baseline｜LIPM/SRBD + OSQP 滚动时域 QP-MPC 基线

## 1. 核心架构
- **状态估计**：从 `UnitreeG1MuJoCoArena`（43-DoF MJCF，`sim_dt=0.0025`，`decimation=8`，50Hz）骨盆状态与投影重力提取 Yaw 对齐局部水平系下的质心位置、线速度、角速度与躯干倾角。
- **滚动时域 QP-MPC**：基于单刚体动力学（SRBD）建立 12 维状态线性化预测模型，采用 OSQP 预编译稀疏工作区在 50Hz 下求解满足线性化摩擦锥与足底力矩边界的最优地面反作用力/力矩（GRW）。
- **落足点规划与雅可比映射**：结合 Raibert + Capture Point 启发式规划抗推力落足点，利用 MuJoCo `mj_jacBodyCom` 与 `mj_jacSite` 雅可比将支撑力矩与摆动腿阻尼逆运动学（DLS IK）映射至 37 维动作空间。
- **安全回退机制**：QP 不可解或数值异常时平滑切换至姿态平衡 PD 兜底策略，确保零 NaN 稳定运行。

## 2. 评测运行
```bash
bash algorithms/02_mpc_baseline/run_eval.sh
```