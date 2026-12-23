# 03_rllib_ppo_compare｜Ray RLlib CPU-Worker PPO 对比实验

## 1. 算法定位与核心差异
- **相比基线核心改动**：用基于 CPU 多进程采样（`EnvRunner`）的 **Ray RLlib PPO** 替换 `00_baseline_biped_ppo` 的全 GPU 张量化 **RSL-RL PPO**，在同一 Unitree G1 物理参数与 `student_122` 122 维零特权观测下，量化比较采样吞吐量（`steps/s`）、跨进程序列化/IPC 瓶颈与收敛特征。
- **深度技术对比与迁移指南**：详见 [RSL_RL_VS_RLLIB.md](../../docs/wiki/RSL_RL_VS_RLLIB.md)。

## 2. 目录文件清单
- `install_rllib_safe.sh`：带 `constraints.txt` 锁版本的安全安装脚本（锁死 `torch==2.7.0+cu128`、`numpy==1.26.0`、`pillow==11.3.0`、`packaging==23.0`，防止破坏 `isaacsim 5.1.0` 与 `isaaclab`）。
- `mujoco_biped_gym_env.py`：封装只读考场 `src/envs/g1_mujoco_arena.py`（`obs_mode="student_122"`）的标准 `gymnasium.Env`。
- `train_rllib_ppo.py`：Ray RLlib PPO 训练与吞吐基准脚本，支持 `--smoke` 冒烟与全量吞吐评测，统一输出 `metrics.csv` 与 `run_meta.json`；若 `ray` 尚未安装则优雅降级提示安全安装命令。
- `config.yaml`：超参数与域随机化配置。
- `run_train.sh`：WSL2 `biped` 环境启动封装（并发安全，不调用 `kill_zombie_sim.sh`）。

## 3. 使用流程
1. **单步校验 Gym 环境（无需安装 Ray）**：
   ```bash
   bash tools/run_in_sim.sh algorithms/03_rllib_ppo_compare/mujoco_biped_gym_env.py
   ```
2. **安全安装 Ray RLlib（确保无并发 `pip` 任务时执行）**：
   ```bash
   bash algorithms/03_rllib_ppo_compare/install_rllib_safe.sh --check-only
   bash algorithms/03_rllib_ppo_compare/install_rllib_safe.sh
   ```
3. **快速冒烟验证**：
   ```bash
   bash algorithms/03_rllib_ppo_compare/run_train.sh --smoke
   ```
4. **CPU 吞吐与收敛基准测试**：
   ```bash
   bash algorithms/03_rllib_ppo_compare/run_train.sh --run_id run_g1_rllib_01 --max_iterations 20 --num_workers 4
   ```
