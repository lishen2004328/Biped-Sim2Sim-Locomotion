# `07_official_asym_ppo`｜官方单阶段端到端非对称 Actor-Critic PPO

## 核心设计
与 `05` / `06` 两阶段“Teacher PPO → Student DAgger 蒸馏”不同，本算法舱对齐 `unitree_rl_gym` / `booster_gym` 官方主流路线，采用**单阶段端到端非对称 PPO** 直接从零收敛：
- **Actor (`policy`)**：仅接收 `188D` (`47D × 4 帧历史`) 零特权机载观测，导出确定性 ONNX；
- **Critic (`critic`)**：接入 `215D`（`188D 传感器历史 + 27D 线速度/地形高程/足端接触力/摩擦与负载特权`），为 Actor 提供无偏特权价值梯度；
- **公平对比**：默认 `--max_iters 750`，与 `500T + 250S` 两阶段总迭代预算 1:1 对齐，并支持 `--scene_mode hardened`（默认，对标 `06`）与 `--scene_mode flat`（对标 `05 v5`）。

## 晚上正式训练与评测命令

```bash
# 1. 启动 750 轮单阶段端到端非对称 PPO 正式训练（默认 hardened 真机域随机化 + 微凹凸地形）
bash algorithms/07_official_asym_ppo/run_train.sh --run_id run_g1_asym_ppo_01 --num_envs 512 --max_iters 750 --seed 42 --no_resume

# 2. 训练完成后执行标准 100-Trials × 3 Seeds 盲测 + 真机压力考场对比 + LaTeX 导出
bash algorithms/07_official_asym_ppo/run_eval.sh --run_id run_g1_asym_ppo_01
```
