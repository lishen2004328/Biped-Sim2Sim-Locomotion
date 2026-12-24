# 双足机器人抗扰运动控制与跨物理引擎 Sim-to-Sim 验证平台

> **Isaac Lab (PhysX GPU) 训练 + 非对称 Teacher-Student 特权蒸馏 + 周期步态平滑控制 + ONNX 零样本跨引擎 MuJoCo 盲测**  
> 对标 **加速进化 Booster T1 (12-DoF)** 与 **宇树 Unitree G1 (12-DoF / 43-DoF)** 双人形平台，同台定量对照 **OSQP QP-MPC** 与 **Ray RLlib**。

---

## 1. 跨引擎 Push Recovery 实景对比（Isaac Lab → MuJoCo 零样本盲测）

在完全陌生的第三方 MuJoCo 考场中，以**纯直行自然人类步态指令**（$v_x = 0.65\,\text{m/s}$、$\mu=0.90$、负载 $+0.50\,\text{kg}$）叠加**两波动态飞入重球撞击推力**（侧向 + 斜前方二次连击，$85\sim 100\,\text{N} \times 0.14\,\text{s}$）并配备撞击与救回区间 **0.50× 慢动作回放**，对 **v5 挺拔自然步态 4 帧历史零特权 ONNX（188 维）** 与 `Pure-PD` 基线同台对比（`0.60s` 轻快步频消除倒立摆摇晃，G1 横滚低至 `0.8°`、左右脚抬高 `8.4 vs 8.0 cm`、髋反相 `-0.95`；T1 髋反相 `-0.83`、横滚从 `7.0°` 降至 `1.7°`）：

| 加速进化 Booster T1 v5 (`98.00 ± 0.82% CFR`) | 宇树 Unitree G1 12-DoF v5 (`93.33 ± 0.47% CFR`) |
| :---: | :---: |
| ![Booster T1 Push Recovery](docs/media/booster_t1_push_recovery.gif) | ![Unitree G1 Push Recovery](docs/media/unitree_g1_12dof_push_recovery.gif) |
| [下载高清 MP4](docs/media/booster_t1_push_recovery.mp4) · [冲击瞬间关键帧](docs/media/booster_t1_impact_frame.png) | [下载高清 MP4](docs/media/unitree_g1_12dof_push_recovery.mp4) · [冲击瞬间关键帧](docs/media/unitree_g1_12dof_impact_frame.png) |

### 极限地形跑酷对比（`08_extreme_terrain_parkour` · 机载 D435i `6×4` 前向深度）

| 11cm 高楼梯上下全程 (`AsymPPO-1500 82.22%` vs `Distill 22.22%`) | 深坑梅花桩 `-35cm` (`AsymPPO-1500 73.3% P2` vs `Distill 10.0% P2`) |
| :---: | :---: |
| ![G1 Parkour Stairs](docs/media/g1_parkour_stairs_compare.gif) | ![G1 Parkour Stones](docs/media/g1_parkour_stones_compare.gif) |
| [下载高清 MP4](docs/media/g1_parkour_stairs_compare.mp4) · [关键帧](docs/media/g1_parkour_stairs_compare_frame.png) | [下载高清 MP4](docs/media/g1_parkour_stones_compare.mp4) · [关键帧](docs/media/g1_parkour_stones_compare_frame.png) |

### Skydive / RUA 异步大小脑分层闭环（`09_skydive_rua_brain` · 零重训热切）

- **核心效果（540 场定量消融 + 延迟压测）**：复用 `07`（平地抗推）与 `08`（高楼梯）ONNX 零重训，通过 `5 Hz` 异步俯视视觉中线大脑（`150ms` 延迟队列 + 看门狗）与 `300ms` 余弦交叉淡入双技能热切，将高楼梯桥全程通过率由 `66.67 ± 7.20%` 提升至 **`90.00 ± 4.71%`（`+23.33%`）**，**边缘坠桥彻底清零（`3.0 → 0.0`）**；`300ms / 500ms` 大脑卡顿下仍保持 `0.0` 坠桥。
- **复合多段热切换与入楼偏航门控（`07↔08↔07`, 360 场盲测）**：在 `平地 95N 横推 → 6 上/下高楼梯 → 终点平地 90N 斜推`（严格 `|y|>=2.45m` 出桥判负）考场中，串级目标航向限幅（`±20°`）将复合通关率由 `45.0±4.1%` 提至 **`51.7±2.4%`**；叠加 **入楼 `±6°` 偏航回正门控**（暂留 `07` 慢速满幅回正）后，入楼平均 `|yaw|` 从 `32.9°` 降至 **`21.7°`（`-34%`）**、边缘坠桥从 `2.7` 狂降至 **`0.3/Seed`（`-88.9%`）**、`CompCFR` 达 **`55.0±7.1%`**。
- 视频与接口：[楼梯中线纠偏 MP4](docs/media/g1_skydive_rua_compare.mp4) · [入楼偏航门控±6° MP4](docs/media/09_复合热切_入楼偏航门控±6度对比.mp4) · [真 VLM Freefall vs PyRUA MP4](docs/media/g1_real_vlm_freefall_vs_pyrua.mp4) · `8091` 端口兼容 **Freefall / PyRUA-Lean** 外部 REST 接入（`POST /api/brain_cmd`、`GET /api/frame.jpg`）。

### 对称版直桥楼梯 v2.1 与复合热切换巅峰战绩（`10_parkour_sym_v2` · `ck250`）

- **治本突破（`rsl_rl` 原生 `2×` 左右镜像增强 + `Mirror Loss` + 直桥悬崖地形 + `wz∈[-0.8,+0.8]` + 强偏航追踪）**：针对体检定位的旧 `08` 四大硬伤（无对称约束导致右髋偏航大 `15×`、左转 `+0.40` 响应仅 `2.3%`、四面金字塔楼梯未见悬崖、`wz` 锁死 `±0.25`），经 `v2` 1500 轮基础对称训练与 **`v2.1` 精修**（从 `model_1400.pt` 保留优化器动量热启动 600 轮，`mirror_coeff=0.3`、`100%` 纯直桥高阶 `0.08~0.14m`、短起步距 `1.0m`），锁定黄金甜点 **`model_250.pt`**（ONNX `diff=1.67e-06`）：
  - **对称性与转向**：纯平地直走 6s `yaw` 从 `-22.0°` 锐减至 **`-3.2°`（`-85.5%`）**，`±0.40 rad/s` 左右转达 **`+0.331 / -0.328`（`82.5%` 绝对镜像对称，左转暴涨 `36×`）**，`±0.80 rad/s` 达 **`+0.659 / -0.655`**。
  - **复合全桥热切换（`07↔10_v2.1↔07`, 240 场严格 `|y|>=2.45m`）**：**`CompCFR` 从 `38.3%`（纯旧 `08`）/ `51.7%`（`09`+旧 `08`）跃升至 `76.7 ± 8.5%`**，`P1=100.0%`、**`P2 楼梯=91.7%`**、**`EdgeFall=0.0`（彻底清零）**、`MaxX=8.01m`；且无需额外刹停门控补丁（无门控 `76.7%` > 加门控 `61.7%`）。

| `09 + 10 v2.1 (ck250)` 全桥扛双推零跌倒 (`95N` + `94N`) | `10 v2` 基础对称版 vs 旧 `08` 纯楼梯直行 |
| :---: | :---: |
| ![G1 Composite Sym v2.1](docs/media/10_复合热切_07接对称v21全桥扛双推.gif) | ![G1 Straight Sym v2](docs/media/10_直桥对称v2_对比旧08楼梯走直线.gif) |
| [下载高清 MP4](docs/media/10_复合热切_07接对称v21全桥扛双推.mp4) · [下楼扛二推帧](docs/media/10_复合热切_07接对称v21全桥扛双推_下楼帧.png) · [终段冲线帧](docs/media/10_复合热切_07接对称v21全桥扛双推_终段帧.png) | [下载高清 MP4](docs/media/10_直桥对称v2_对比旧08楼梯走直线.mp4) · [关键帧](docs/media/10_直桥对称v2_对比旧08楼梯走直线_关键帧.png) |

---

## 2. 核心技术架构与突破亮点

```mermaid
flowchart LR
    subgraph Train["训练期：NVIDIA Isaac Lab (GPU PhysX · 512 Envs)"]
        T["Teacher PPO (74/149 维)<br/>含地形高程+足端接触力+摩擦/负载特权"] -->|DAgger 在线动作蒸馏| S["Student 策略 (47/488 维)<br/>仅用 IMU + 关节编码器 + 步态时钟"]
        R["周期步态相位奖 +<br/>action_rate / dof_acc / torque 平滑惩罚"] --> T
    end
    subgraph Export["部署导出：确定性推理图"]
        S -->|export_policy_as_onnx<br/>ORT 误差 < 2e-6| ONNX["零特权 ONNX 模型<br/>(batch=1, CPU 推理)"]
    end
    subgraph Eval["盲测期：MuJoCo 100 Trials × 3 Seeds [42,43,44]"]
        ONNX -->|零样本直迁| M["DR 抗扰考场<br/>摩擦 0.5~1.25 · 负载 -1~+2 kg<br/>突发水平推力 40~120 N × 0.12s"]
        MPC["经典对照：50Hz SRBD + OSQP QP-MPC<br/>(均值 0.6071 ms/step, 零失败)"] -.-> M
        RLLIB["框架对照：Ray RLlib (2.52.1)<br/>4 CPU Workers 吞吐基准"] -.-> Eval
    end
```

1. **双平台高成功率零样本 Sim-to-Sim**：在真实机载**零特权观测**下，最终 **v5 挺拔自然步态**（`0.60s` 快步频 + 强锁躯干横滚/劈腿 + 高追速）兼顾了极佳观感与顶尖抗扰：**Booster T1 v5** 创下 **`98.00 ± 0.82%`** CFR 历史最佳（`Surv 3.973s`，`roll_std = 1.7°`，`hp_corr = -0.83`，85N 双撞击稳走 `2.91m`）；**Unitree G1 12-DoF v5** 取得 **`93.33 ± 0.47%`** CFR（`Surv 3.916s`，`roll_std = 0.8°`，`pitch_std = 1.0°`，左右抬脚 `8.4 vs 8.0 cm`，`hp_corr = -0.95`，100N 双撞击稳走 `2.82m`；另单帧版 **`99.33%`**、v2 速度跟踪最佳 `0.237`）。
2. **定位并解决跨物理引擎与四代步态局部最优鸿沟**：攻克 `T1_locomotion.xml` 默认 `condim="1"` 与 `geom_priority=1` 叠加导致的“零切向摩擦冰面”陷阱、G1 官方 MJCF 缺失 `armature` 引起的 `QACC NaN` 发散、`obs_normalization` KL 锁死，以及“原地抖腿站桩 → 双腿并跳 → 高低脚拖步 → 慢步频摆腰晃动”四代步态演进痛点，结合 **4 帧 `term-major` 降噪历史**与 `0.60s` 时钟实现昂首挺拔的自然人类步行与抗推救回。
3. **Sim-to-Real 全域加固与 C++17 实时安全保护环 (`06_sim2real_hardened`)**：在 `v5` 挺拔自然步态上补齐真机落地四大物理鸿沟验证——① 亚步级 `10~25 ms` 随机控制延迟队列；② `±15%` PD 增益漂移 + `0.05~0.45 Nm` 关节静摩擦 + `±15%` 转子惯量随机化；③ `±2 cm` 微凹凸与缓坡盲走地形；④ 零堆分配 **C++17 安全保护环** (`libsafety_guard.so`：位置感知软限位屏障 Control Barrier + 斜坡速率限幅 + 96% 力矩包络 + 58° 急停纯阻尼卸力 + NaN 哨兵）。在标准考场反升至 **`98.67 ± 0.47%`** CFR（`roll_std = 0.56°`）；在全量恶劣真机压力考场下取得 **`71.67 ± 4.19%`** CFR（较纯平地 `v5` 的 `56.67%` 提升 **`+15.00%`**，抖振降低 `28.7%`）。
4. **单阶段端到端非对称 PPO vs 两阶段蒸馏 1:1 消融 (`07_official_asym_ppo`)**：在完全相同的 `188D` 零特权观测、`06` 全域真机扰动环境与 `750` 轮迭代预算下，单阶段非对称 PPO（Actor `188D` 盲走 / Critic `215D` 特权）因消除了“特权 Teacher → 盲走 Student”的不可实现性拟合间隙（Realizability Gap），在标准黄金考场刷新全场最高 **`99.67 ± 0.47%`** CFR（`vx=0.646 m/s`, `height=0.7888 m`），在恶劣真机压力考场飙升至 **`87.67 ± 0.47%`**（+ C++ 安全护盾 **`86.67 ± 2.05%`**），较两阶段蒸馏 `06`（`71.67%`）再跃升 **`+15~16%`**；同时量化出两阶段蒸馏在扭矩平滑度（`15.90` vs `23.33`）与早期收敛速度上的互补优势。
5. **极限地形视觉跑酷突破 (`08_extreme_terrain_parkour`)**：构建 8×8 课程高楼梯（`5~16 cm` 上下行）与 `-35 cm` 深坑梅花桩，部署端接入 `6×4` 带噪模拟机载 D435i 前向深度栅格（`212D`）。同等 800 轮下端到端非对称 PPO（`67.78 ± 5.67%`）显著优于两阶段蒸馏（`22.22 ± 5.67%`）；进一步采用“单进程直通 1500 轮 + 温和 L2 防偏航漂移 + 独立 MuJoCo 峰值选优 (`ck1150`)”后，`run_parkour_asym_1500` 将高楼梯上下全程拉升至 **`82.22 ± 7.86%`** CFR（`Pass2m = 100.0%`、`Pass3.5m = 87.8%`、`Surv = 7.57s`，9 秒视频零跌倒贯通 `5.92 m`），梅花桩前段过桩率 `Pass2m` 同步飙升 3.3× 至 **`73.3%`**（`MaxX = 2.84 m`）。
6. **经典控制 QP-MPC 与分布式框架量化对照**：零训练实现 50 Hz `SRBD + OSQP QP-MPC`（`0.6071 ms/step`, `0/28215` 回退），定量实证固定步频线性化 MPC 在高强横推下（`0.00%` CFR / `1.881s` 存活）与 RL 策略的抗扰代差；通过 `constraints.txt` 安全锁版安装 `ray==2.52.1`，同机实测单机 GPU `RSL-RL`（`~7,958 steps/s`）相比 4-Worker CPU `Ray RLlib`（`1,387 steps/s`）具备 **5.74×** 采样吞吐优势。
7. **从“控制补丁”到“策略对称治本”闭环（`10_parkour_sym_v2`）**：引入 `rsl_rl` 原生 `symmetry_cfg`（含 `gait_clock` 半周期 π 翻转、`D435i 4×6` 行翻转与 `TensorDict` 2× 增强），结合两阶段直桥课程精修（`v2.1 ck250`）实现 **`82.5%` 绝对镜像左右转向**与 **`76.7±8.5%` 复合全桥双推通关率（`P2=91.7%`, `EdgeFall=0.0`）**，并在实景视频中无跌倒冲线 `X=11.48m`（正面硬扛 `95N` 与 `94N` 双飞球冲击）。

---

## 3. 全量算法舱 100-Trials × 3 Seeds 实测榜单

> 统一盲测协议：Seeds `[42, 43, 44]` 各跑满 `100` 次蒙特卡洛试验（共 `300 Trials`，单次 `4.00s`），随机地面摩擦 `[0.5, 1.25]`、躯干附加负载 `[-1.0, +2.0] kg`、随机水平推力 `[40, 120] N`（持续 `0.12s`）。结果按 $\mu \pm \sigma$ 汇报：

| 算法舱 | Run ID | 平台与观测维度 | CFR (%) ↑ | Survival (s) ↑ | Vel RMSE ↓ | Smoothness ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`07_official_asym_ppo`** | `run_g1_asym_ppo_01` | G1 12-DoF · **188 维端到端非对称 PPO (全域加固)** | **`99.67 ± 0.47`** | `3.994 ± 0.008` | `0.350 ± 0.002` | `23.33 ± 0.37` |
| **`06_sim2real_hardened`** | `run_g1_sim2real_01` | G1 12-DoF · **188 维 Sim-to-Real 全域加固 + C++ 安全护盾** | **`98.67 ± 0.47`** | **`3.988 ± 0.004`** | `0.308 ± 0.006` | `15.90 ± 0.08` |
| **`05_g1_12dof_aligned_distill`** | `run_g1_12dof_01` | G1 12-DoF 同源 · **47 维零特权** | **`99.33 ± 0.47`** | **`3.998 ± 0.003`** | `0.272 ± 0.004` | **`14.15 ± 0.52`** |
| **`05_g1_12dof_aligned_distill`** | `run_g1_12dof_v5` | G1 12-DoF 同源 · **188 维挺拔自然步态 (0.60s)** | **`93.33 ± 0.47`** | **`3.916 ± 0.018`** | `0.366 ± 0.004` | `16.08 ± 0.20` |
| `05_g1_12dof_aligned_distill` | `run_g1_12dof_v3` | G1 12-DoF 同源 · 188 维纯交替步态 | **`96.67 ± 2.05`** | **`3.969 ± 0.018`** | `0.425 ± 0.010` | **`14.20 ± 0.07`** |
| `05_g1_12dof_aligned_distill` | `run_g1_12dof_v4` | G1 12-DoF 同源 · 188 维对称慢频版 | `95.67 ± 3.30` | `3.945 ± 0.043` | `0.751 ± 0.012` | `21.68 ± 0.17` |
| `05_g1_12dof_aligned_distill` | `run_g1_12dof_v2` | G1 12-DoF 同源 · 188 维强追速版 | `88.67 ± 1.25` | `3.882 ± 0.020` | **`0.237 ± 0.006`** | `23.68 ± 0.31` |
| **`04_booster_t1_distill`** | `run_t1_distill_v5` | Booster T1 同源 · **188 维挺拔自然步态 (0.60s)** | **`98.00 ± 0.82`** | **`3.973 ± 0.012`** | `0.472 ± 0.004` | `23.14 ± 0.12` |
| `04_booster_t1_distill` | `run_t1_distill_v2` | Booster T1 同源 · 188 维强追速版 | `96.00 ± 1.63` | `3.955 ± 0.016` | `0.309 ± 0.004` | `22.56 ± 0.27` |
| `04_booster_t1_distill` | `run_t1_distill_v4` | Booster T1 同源 · 188 维对称慢频版 | `85.00 ± 6.16` | `3.756 ± 0.103` | `0.681 ± 0.027` | `22.24 ± 0.15` |
| `04_booster_t1_distill` | `run_t1_distill_v3` | Booster T1 同源 · 188 维纯交替步态 | `80.00 ± 3.56` | `3.716 ± 0.067` | `0.584 ± 0.026` | **`21.44 ± 0.04`** |
| `04_booster_t1_distill` | `run_t1_distill_01` | Booster T1 同源 · 47 维单帧 | `91.00 ± 3.56` | `3.901 ± 0.035` | `0.681 ± 0.005` | `105.71 ± 0.22` |
| `00_baseline_biped_ppo` | `run_g1_rsl_01` | G1 异构 · 123 维含线速度真值 | `77.67 ± 1.89` | `3.798 ± 0.031` | `0.518 ± 0.007` | `34.92 ± 0.58` |
| `01_teacher_student_distill` | `run_g1_distill_hist4` | G1 异构 · **488 维 4 帧历史零特权** | `35.33 ± 0.94` | `3.138 ± 0.054` | `0.620 ± 0.012` | `22.22 ± 0.44` |
| `01_teacher_student_distill` | `run_g1_distill_01` | G1 异构 · 122 维单帧零特权 | `17.00 ± 1.63` | `2.078 ± 0.046` | `0.822 ± 0.002` | `22.20 ± 0.86` |
| `02_mpc_baseline` | `run_mpc_g1_01` | G1 43-DoF · 50Hz OSQP QP-MPC | `0.00 ± 0.00` | `1.881 ± 0.013` | `0.718 ± 0.007` | `42.32 ± 0.21` |
| `Pure-PD Baseline` | `G1 43 / G1 12 / T1` | MuJoCo 零训练默认 PD 对照 | `0.00 ± 0.00` | `1.505 / 1.178 / 0.613` | `0.433 / 0.475 / 0.352` | `2.45 / 1.48 / 5.46` |

- **真机恶劣压力考场同台对比 (`06` / `07` 300 Trials)**：同时叠加 `10~25 ms` 随机亚步延迟、`±15%` PD 增益漂移、`0.15~0.55 Nm` 关节静摩擦、`±2 cm` 随机微凹凸高度场与 `40~120 N` 推力：`05 v5` 平地策略跌至 `56.67 ± 2.62%`（`VelRMSE 0.631` / `Smooth 30.07`）；`06` 两阶段蒸馏加固达 `70.33 ± 0.94%`（+ C++17 护盾 **`71.67 ± 4.19%`**, `Smooth 21.44`）；**`07` 单阶段非对称 PPO 飙升至 `87.67 ± 0.47%`（+ C++17 护盾 `86.67 ± 2.05%`, `VelRMSE 0.466~0.484`）**。
- **极限高楼梯 + 深坑梅花桩同台对比 (`08_extreme_terrain_parkour`, 30 Trials × 3 Seeds)**：
  - **高楼梯上下行 (`stairs`, 8~14cm)**：`run_parkour_asym_1500` (`ck1150`) 达 **`82.22 ± 7.86%` CFR**（`Pass2m 100.0%` / `Pass3.5m 87.8%` / `MaxX 4.82m` / `Surv 7.57s`） > `run_parkour_asym_ppo` (800轮) `67.78 ± 5.67%`（`Pass3.5m 90.0%` / `MaxX 4.93m`） >> `run_parkour_distill` (550T+250S) `22.22 ± 5.67%`（`Pass2m 57.8%` / `Pass3.5m 20.0%`）。
  - **深坑梅花桩 (`stepping_stones`, -35cm坑 / 10~18cm缝)**：`run_parkour_asym_1500` 达 `Pass2m 73.3%` / `Pass3.5m 28.9%` / `MaxX 2.84m` / `Surv 3.82s` / `CFR 3.33%` vs `run_parkour_asym_ppo` `Pass2m 22.2%` / `MaxX 1.85m` vs `run_parkour_distill` `Pass2m 10.0%` / `0.00%` CFR。
- **分布式采样对比 (`03_rllib_ppo_compare`)**：4 CPU Workers 运行 `run_g1_rllib_01`（20 轮 / 81,920 步耗时 `75.24s`）实测均值 **`1,387 steps/s`**（峰值 `1,453`）；详见 [RSL_RL_VS_RLLIB.md](docs/wiki/RSL_RL_VS_RLLIB.md)。

---

## 4. 目录导航与一键复现（WSL2 `biped` 环境）

```text
├── src/
│   ├── envs/        # G1 / T1 MuJoCo Sim-to-Sim 抗扰验证考场
│   ├── assets/      # Unitree G1 与 Booster T1 官方 URDF / MJCF 资产
│   └── core/        # ONNX 推理校验器与基线核心接口
├── algorithms/      # 00~10 十一个完全自包含的算法实验舱（含蒸馏、非对称PPO、C++安全护盾、跑酷、异步大小脑与对称版直桥楼梯 v2.1）
├── tools/           # GPU Guard、LaTeX 榜单导出、中文水印与 MuJoCo 对比录屏工具
└── docs/            # media/ 对比视频（新视频遵循中文命名规范）与 wiki/ 全周期科研台账
```

```bash
# -1. 复现对称版直桥楼梯 v2.1 体检、复合热切换盲测与中文命名对比视频
bash tools/run_in_sim.sh algorithms/10_parkour_sym_v2/test_symmetry_unit.py
bash tools/run_in_sim.sh algorithms/10_parkour_sym_v2/eval_sym_v2_vs_08.py --trials 20 --seeds 42 43 44
MUJOCO_GL=glfw bash tools/run_in_sim.sh algorithms/10_parkour_sym_v2/render_v21_composite_zh.py

# 0. 运行极限高楼梯 + 深坑梅花桩双赛道 blind eval 与 9s 对比视频
bash algorithms/08_extreme_terrain_parkour/run_eval.sh --asym_run_id run_parkour_asym_1500 --distill_run_id run_parkour_distill --trials 30 --seeds 42 43 44
MUJOCO_GL=glfw bash tools/run_in_sim.sh algorithms/08_extreme_terrain_parkour/render_parkour_video.py --asym_run_id run_parkour_asym_1500 --distill_run_id run_parkour_distill

# 1. 运行官方单阶段非对称 PPO 标准盲测与恶劣真机压力场对比
bash algorithms/07_official_asym_ppo/run_eval.sh --run_id run_g1_asym_ppo_01

# 2. 运行 Sim-to-Real 全域加固 + C++17 安全保护环标准盲测与恶劣真机考场同台对比
bash algorithms/06_sim2real_hardened/run_eval.sh --run_id run_g1_sim2real_01 --baseline_run_id run_g1_12dof_v5

# 2. 运行 Unitree G1 同源 12-DoF 100-Trials × 3 Seeds 盲测与 IEEE LaTeX 导出
bash algorithms/05_g1_12dof_aligned_distill/run_eval.sh --run_id run_g1_12dof_01 --trials 100 --seeds 42 43 44

# 2. 运行 Booster T1 100-Trials × 3 Seeds 盲测
bash algorithms/04_booster_t1_distill/run_eval.sh --run_id run_t1_distill_01 --trials 100 --seeds 42 43 44

# 3. 运行 50Hz OSQP QP-MPC 经典控制盲测
bash algorithms/02_mpc_baseline/run_eval.sh --trials 100 --seeds 42 43 44

# 4. 导出最新 IEEE 论文 LaTeX 对比表格 / 重绘双足抗推力对比视频
bash tools/run_in_sim.sh tools/plot/export_latex_table.py
MUJOCO_GL=glfw bash tools/run_in_sim.sh tools/plot/render_push_recovery_video.py

# 5. 启动 8089 端口实时科研实验监控大屏
bash tools/run_in_sim.sh web_monitor.py
```
