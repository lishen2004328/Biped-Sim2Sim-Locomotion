# Biped_Sim2Sim_Workspace 科研知识图谱 (LLM Wiki Index)

> 本目录维护双足运动控制与 Sim-to-Sim 迁移全周期演进账本，架构对齐 `UAV_Workspace`。

## 1. 核心模块导航
- [TIMELINE.md](./TIMELINE.md)：项目演进时间线 (`#timeline`)
- [PITFALLS.md](./PITFALLS.md)：工程与双足 RL 踩坑错题本 (`#pitfall`)
- [LESSONS.md](./LESSONS.md)：假设验证与奖励调参规律 (`#lesson`)
- [RSL_RL_VS_RLLIB.md](./RSL_RL_VS_RLLIB.md)：RSL-RL 与 Ray RLlib 架构对比与迁移指南
- [RESUME_STAR.md](./RESUME_STAR.md)：简历 STAR 经历与面试深挖题库 (`#career`)

## 2. 算法独立档案
| 算法舱 | 中文差异定位 | 当前状态 |
| :--- | :--- | :---: |
| `00_baseline_biped_ppo` | 基线：Unitree G1 IsaacLab RSL-RL 518 轮长训 (123 维含 `base_lin_vel`) + ONNX 导出 | 🟢 Stage 1-5 已验收 |
| `01_teacher_student_distill` | G1 非对称特权蒸馏 (750T+250S) + 周期步态相位奖 + 平滑惩罚 (122 维零特权) | 🟢 Stage 1-5 已验收 |
| `02_mpc_baseline` | 经典控制基线：零训练 50Hz SRBD + OSQP 滚动时域 QP-MPC + Capture Point + 雅可比映射 | 🟢 Stage 1-5 已验收 |
| `03_rllib_ppo_compare` | 框架对比基线：Ray RLlib (`2.52.1`) 4-Worker CPU PPO 吞吐与收敛实测对照 | 🟢 训练与吞吐基准已验收 |
| `04_booster_t1_distill` | Booster T1 官方 12-DoF 同源 URDF↔MJCF 零特权蒸馏 (500T+250S) + 步态相位奖 + 强 DR | 🟢 Stage 1-5 已验收 |
| `05_g1_12dof_aligned_distill` | Unitree G1 官方同源 `g1_12dof.urdf↔xml` + 88/139/50Nm 对齐 + 47/188 维零特权蒸馏 | 🟢 Stage 1-5 已验收 |
| `06_sim2real_hardened` | 在 G1 v5 上注入 `10~25ms` 延迟 + `±15%` PD/摩擦扰动 + `±2cm` 微凹凸盲走 + C++17 实时安全护盾 | 🟢 Stage 1-5 已验收 |
| `07_official_asym_ppo` | 官方单阶段端到端非对称 PPO（Actor 188D 零特权 / Critic 215D 特权），免除两阶段蒸馏拟合损耗 | 🟢 Stage 1-5 已验收 |
| `08_extreme_terrain_parkour` | 8×8 课程高楼梯(16cm)+深坑梅花桩(-35cm) + D435i 24D 前向深度栅格 + MuJoCo 3D 双赛道对比 | 🟢 Stage 1-5 已验收 |
| `09_skydive_rua_brain` | 零重训：5Hz 异步俯视视觉大脑 + 8091 Web 流 + 07↔08 双技能热切（兼容 Freefall / PyRUA-Lean） | 🟢 Stage 1-5 已验收 |

## 3. 100-Trials × 3 Seeds Sim-to-Sim Push Recovery 榜单
| 算法 / Run ID | 引擎跨域链路 | 抗跌倒成功率 (CFR) ↑ | 平均存活 (s) ↑ | 速度跟踪误差 ↓ | 平均扭矩平滑度 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`07_official_asym_ppo / run_g1_asym_ppo_01`** (188D 端到端非对称 PPO) | `Isaac Lab -> MuJoCo (G1 12-DoF 标准考场)` | **`99.67 ± 0.47 %`** | `3.994 ± 0.008` | `0.350 ± 0.002` | `23.33 ± 0.37` |
| **`07_official_asym_ppo`** (无护盾 / + C++17 Guard) | `Isaac Lab -> MuJoCo (真机恶劣压力考场)` | **`87.67 ± 0.47 %`** / `86.67 ± 2.05 %` | `3.829` / `3.805` | `0.466` / `0.484` | `23.10` / `23.30` |
| **`06_sim2real_hardened / run_g1_sim2real_01`** (188 维延迟/PD/凹凸加固) | `Isaac Lab -> MuJoCo (G1 12-DoF 标准考场)` | **`98.67 ± 0.47 %`** | **`3.988 ± 0.004`** | `0.308 ± 0.006` | `15.90 ± 0.08` |
| **`06_sim2real_hardened + C++17 Guard`** (10~25ms延迟+PD漂移+静摩擦+±2cm凹凸) | `Isaac Lab -> MuJoCo (真机恶劣压力考场)` | **`71.67 ± 4.19 %`** | `3.615 ± 0.044` | `0.523 ± 0.023` | `21.44 ± 0.58` |
| `05 v5 (平地策略 @ 真机恶劣压力考场)` | `Isaac Lab -> MuJoCo (真机恶劣压力考场)` | `56.67 ± 2.62 %` | `3.312 ± 0.109` | `0.631 ± 0.034` | `30.07 ± 0.52` |
| **`05_g1_12dof_aligned_distill / run_g1_12dof_01`** (47 维零特权) | `Isaac Lab -> MuJoCo (G1 12-DoF 同源)` | **`99.33 ± 0.47 %`** | **`3.998 ± 0.003`** | `0.272 ± 0.004` | **`14.15 ± 0.52`** |
| **`05_g1_12dof_aligned_distill / run_g1_12dof_v5`** (188 维挺拔自然步态 0.60s) | `Isaac Lab -> MuJoCo (G1 12-DoF 同源)` | **`93.33 ± 0.47 %`** | **`3.916 ± 0.018`** | `0.366 ± 0.004` | `16.08 ± 0.20` |
| `05_g1_12dof_aligned_distill / run_g1_12dof_v3` (188 维纯交替步态) | `Isaac Lab -> MuJoCo (G1 12-DoF 同源)` | **`96.67 ± 2.05 %`** | **`3.969 ± 0.018`** | `0.425 ± 0.010` | **`14.20 ± 0.07`** |
| `05_g1_12dof_aligned_distill / run_g1_12dof_v4` (188 维对称慢频版) | `Isaac Lab -> MuJoCo (G1 12-DoF 同源)` | `95.67 ± 3.30 %` | `3.945 ± 0.043` | `0.751 ± 0.012` | `21.68 ± 0.17` |
| `05_g1_12dof_aligned_distill / run_g1_12dof_v2` (188 维强追速版) | `Isaac Lab -> MuJoCo (G1 12-DoF 同源)` | `88.67 ± 1.25 %` | `3.882 ± 0.020` | **`0.237 ± 0.006`** | `23.68 ± 0.31` |
| `Pure-PD Baseline` (G1 12-DoF) | `MuJoCo (G1 12-DoF 同源)` | `0.00 ± 0.00 %` | `1.178 ± 0.003` | `0.475 ± 0.007` | `1.48 ± 0.02` |
| **`04_booster_t1_distill / run_t1_distill_v5`** (188 维挺拔自然步态 0.60s) | `Isaac Lab -> MuJoCo (Booster T1 12-DoF)` | **`98.00 ± 0.82 %`** | **`3.973 ± 0.012`** | `0.472 ± 0.004` | `23.14 ± 0.12` |
| `04_booster_t1_distill / run_t1_distill_v2` (188 维强追速版) | `Isaac Lab -> MuJoCo (Booster T1 12-DoF)` | `96.00 ± 1.63 %` | `3.955 ± 0.016` | `0.309 ± 0.004` | `22.56 ± 0.27` |
| `04_booster_t1_distill / run_t1_distill_v4` (188 维对称慢频版) | `Isaac Lab -> MuJoCo (Booster T1 12-DoF)` | `85.00 ± 6.16 %` | `3.756 ± 0.103` | `0.681 ± 0.027` | `22.24 ± 0.15` |
| `04_booster_t1_distill / run_t1_distill_v3` (188 维纯交替步态) | `Isaac Lab -> MuJoCo (Booster T1 12-DoF)` | `80.00 ± 3.56 %` | `3.716 ± 0.067` | `0.584 ± 0.026` | **`21.44 ± 0.04`** |
| `04_booster_t1_distill / run_t1_distill_01` (47 维单帧) | `Isaac Lab -> MuJoCo (Booster T1 12-DoF)` | `91.00 ± 3.56 %` | `3.901 ± 0.035` | `0.681 ± 0.005` | `105.71 ± 0.22` |
| `Pure-PD Baseline` (T1) | `MuJoCo (Booster T1 12-DoF)` | `0.00 ± 0.00 %` | `0.613 ± 0.001` | `0.352 ± 0.005` | `5.46 ± 0.02` |
| `00_baseline_biped_ppo / run_g1_rsl_01` (518 iters, 123 维) | `Isaac Lab -> MuJoCo (G1 43-DoF)` | `77.67 ± 1.89 %` | `3.798 ± 0.031` | **`0.518 ± 0.007`** | `34.92 ± 0.58` |
| `01_teacher_student_distill / run_g1_distill_hist4` (488 维 4 帧零特权) | `Isaac Lab -> MuJoCo (G1 43-DoF)` | `35.33 ± 0.94 %` | `3.138 ± 0.054` | `0.620 ± 0.012` | **`22.22 ± 0.44`** |
| `01_teacher_student_distill / run_g1_distill_01` (122 维单帧零特权) | `Isaac Lab -> MuJoCo (G1 43-DoF)` | `17.00 ± 1.63 %` | `2.078 ± 0.046` | `0.822 ± 0.002` | **`22.20 ± 0.86`** |
| `02_mpc_baseline / run_mpc_g1_01` (OSQP `0.6071 ms/step`) | `MuJoCo (G1 43-DoF)` | `0.00 ± 0.00 %` | `1.881 ± 0.013` | `0.718 ± 0.007` | `42.32 ± 0.21` |
| `Pure-PD Baseline` (G1) | `MuJoCo (G1 43-DoF)` | `0.00 ± 0.00 %` | `1.505 ± 0.009` | `0.433 ± 0.005` | `2.45 ± 0.03` |

> **框架采样吞吐对比**：`00_baseline_biped_ppo` (GPU 张量化 RSL-RL, 512 envs) 稳态约 **7,958 steps/s**（峰值 `9,467`）vs `03_rllib_ppo_compare` (`run_g1_rllib_01`, Ray 2.52.1 4 CPU Workers) 实测均值 **1,387 steps/s**（峰值 `1,453`）。
