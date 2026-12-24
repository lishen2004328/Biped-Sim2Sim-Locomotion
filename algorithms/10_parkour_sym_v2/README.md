# 10_parkour_sym_v2｜对称版直桥楼梯 v2

立项目的：彻底治本 `08_extreme_terrain_parkour` 体检暴露的四大根因（无左右镜像对称约束导致右髋偏航动作大 15 倍、左转指令跟踪率仅 2.3%、四面金字塔楼梯未见过直桥悬崖、训练 `wz` 锁死 `[-0.25, +0.25]`）。

## 相对 `08` 的 4 项唯一核心改动

| 模块 | 旧 `08` (`run_parkour_asym_1500`) | 新 `10` (`parkour_sym_v2`) |
| :--- | :--- | :--- |
| 左右镜像对称性 | 无（单种子学瘸） | `rsl_rl` 原生 `use_data_augmentation=True` + `use_mirror_loss=True` (`coeff=1.0`)，含半周期 `gait_clock` 翻转 |
| 地形拓扑 | 四面金字塔楼梯 + 梅花桩 | **直桥上下楼梯（6 上 + 顶台 + 6 下 + 两侧悬崖 `-0.35m`）** + 25% 平地抗推混训课程 |
| 转向指令范围 | `ang_vel_z ∈ [-0.25, +0.25]` | **`ang_vel_z ∈ [-0.80, +0.80] rad/s`**（`lin_vel_y ∈ [-0.20, +0.20]`） |
| 偏航追踪奖励 | `exp(std=0.25, w=2.0)` + `L2(w=-0.15)` | **`exp(std=0.15, w=3.5)` + `L2(w=-0.50)`** + `feet_stumble=-1.5` |

> 部署接口保持 **100% 兼容 212D**（`188D` 本体历史 + `24D` D435i），训完可直接无缝挂载至 `09_skydive_rua_brain` 替换旧 `08`！

## 待其他项目跑完后一键启动

```bash
# 1. 离线对称算子单测（零 GPU，已通过）
bash tools/run_in_sim.sh algorithms/10_parkour_sym_v2/test_symmetry_unit.py

# 2. 正式训练 1500 轮（约 55~65 分钟，含前置 GPU Guard 与断点续训）
bash algorithms/10_parkour_sym_v2/run_train.sh run_parkour_sym_v2_1500 1500 512 42

# 3. 验收红线（训完后逐项对照旧 08）
#    - 纯平地直走 6s：|yaw| < 3°, 左右髋偏航均值差 < 0.03
#    - ±0.40 rad/s 左右转：双侧跟踪率 > 65%（修复旧 08 左转 2.3%）
#    - 复合热切 240 场：CompCFR 冲刺 80%+（基线旧 08/09 为 51.7%~55.0%）
#    - 对比视频命名（AGENTS.md 第 8 条）：10_直桥对称v2_对比旧08楼梯走直线.mp4
```
