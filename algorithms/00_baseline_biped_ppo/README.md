# 00_baseline_biped_ppo｜双足基线 (非对称 Actor-Critic + 周期步态奖励)

## 1. 核心架构
- **Student Actor**：仅输入 47 维真实传感器观测（角速度、投影重力、速度指令、12 关节位置/速度、上步动作、正弦步态时钟）。
- **Teacher Critic**：额外输入 23 维特权物理量（真实线速度、地形高程扫描、足端接触力、摩擦与负载）。
- **跨域迁移**：训练后导出确定性 ONNX 推理图，并在只读 `MuJoCoBipedArena` 中进行 Push Recovery 测试。
