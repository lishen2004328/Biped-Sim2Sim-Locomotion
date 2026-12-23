# RSL-RL vs Ray RLlib 技术对比与迁移指南

> 本文档面向 `Biped_Sim2Sim_Workspace` 双足控制研发，对比本仓库实测的 **GPU 张量化 RSL-RL**（`00_baseline_biped_ppo`）与 **CPU 多进程 Ray RLlib**（`03_rllib_ppo_compare`）在架构数据流、采样吞吐瓶颈、Gymnasium 封装映射、超参数迁移与依赖安全隔离上的核心差异。

---

## 1. 架构本质对比：On-GPU 张量化 vs CPU-Worker 分布式

```mermaid
flowchart LR
    subgraph RSL["RSL-RL + Isaac Lab（全链路驻留显存）"]
        A1["PhysX GPU 512~2048 Envs"] -->|"CUDA 显存零拷贝 Tensor"| A2["RslRlVecEnvWrapper"]
        A2 -->|"GPU RolloutStorage"| A3["PyTorch ActorCritic / PPO Update"]
        A3 -->|"显存原地权重更新"| A1
    end

    subgraph RLLIB["Ray RLlib + MujocoBipedGymEnv（CPU 多进程 IPC）"]
        B1["CPU EnvRunner × N (MuJoCo C++)"] -->|"NumPy 采样片段"| B2["Plasma Object Store / Arrow 序列化"]
        B2 -->|"跨进程 IPC + H2D 拷贝"| B3["Learner (CPU/GPU PPO Update)"]
        B3 -->|"权重广播反序列化"| B1
    end
```

### 核心量化指标对照（基于本仓库 `00_baseline_biped_ppo` 实测基线）

| 对比维度 | `RSL-RL` (`00_baseline_biped_ppo`) | `Ray RLlib` (`03_rllib_ppo_compare`) |
| :--- | :--- | :--- |
| **物理引擎与观测流** | Isaac Lab GPU PhysX（`cuda:0` 端到端张量） | CPU MuJoCo `UnitreeG1MuJoCoArena`（NumPy 数组） |
| **采样并行方式** | 单进程单卡 `512~2048` 向量化环境同帧步进 | 多进程 `EnvRunner`（通常 `4~16` CPU 核心） |
| **实测采样吞吐 (`steps/s`)** | **7,000 ~ 8,391+ steps/s**（518 轮稳态均值 **7,958**，最高 **9,467**，见 `run_g1_rsl_01/logs/metrics.csv`） | **实测 `1,387 steps/s`**（峰值 **1,453 steps/s**，`4 Workers × batch=4096`，20 轮耗时 `75.24s`；单核冒烟 `334 steps/s`） |
| **614 万步训练总耗时** | **~13 分钟**（`793.52s` 完成 500 轮追加训练，`512 envs × 24 steps`） | 同等步数按实测 `1,387 steps/s` 推算需 **~73.8 分钟**（慢约 **5.74 倍**） |
| **跨引擎推理产物** | `export_policy_as_onnx` 一键导出确定性 `batch=1` 图（误差 `< 5e-7`） | 需通过 `RLModule` / `Policy.export_model` 导出并二次对齐动作裁剪 |
| **典型适用定位** | **主训练引擎**：高速大批量 On-Policy 运动策略与特权蒸馏训练 | **跨域/多机对比框架**：标准 Gymnasium 生态复用、多算法快速对比、分布式 CPU 仿真器调度 |

---

## 2. 序列化、IPC 与内存拷贝瓶颈深度剖析

在双足高频控制（`50 Hz` 控制频率，每步 122~123 维浮点观测 + 37 维动作）下，`Ray RLlib` 相比 `RSL-RL` 的吞吐损失主要来自以下四重开销：

1. **进程间序列化与反序列化（Pickle / Arrow / Plasma）**：
   - `RSL-RL` 通过 `RslRlVecEnvWrapper` 直接将 `torch.Tensor` 留在 GPU 显存，`obs_buf` 与 `act_buf` 仅传递指针引用，**零序列化开销**。
   - `Ray RLlib` 的每个 `EnvRunner` 都是独立 Python 子进程；每个 `SampleBatch` / `MultiAgentEpisode` 需将 NumPy 数组打包序列化写入 Ray Object Store，再由 Learner 进程反序列化拉取，高频小包（`122 floats/step`）下序列化 CPU 占比显著上升。
2. **CPU-GPU 数据搬运（H2D / D2H）与同步屏障**：
   - 当 `RLlib` 使用 CPU 采样 + GPU Learner 时，每轮收集 `4,096~12,288` 步样本必须经历 `CPU NumPy -> Tensor -> PCIe H2D -> GPU`，训练后再 `GPU -> CPU` 广播策略权重给全部 Worker；而 `RSL-RL` 采样与反向传播同处 `cuda:0`，无 PCIe 往返。
3. **Python 逐环境步进循环 vs CUDA Kernel 批处理**：
   - `MujocoBipedGymEnv` 在 Python 层每次只推进 1 个环境（内部 `decimation=8` 次 `mujoco.mj_step`），存在 Python 函数调用与 GIL/子进程调度税；`Isaac Lab` 在单个 CUDA Kernel 内并行求解 512 个机器人 articulation 动力学。
4. **观测归一化引发的算法隐患（对齐 `PITFALLS.md R2`）**：
   - 本仓库 `run_g1_rsl_01` 曾验证：在双足早期频繁跌倒重开阶段若开启在线观测归一化，会导致 KL 散度虚高并锁死自适应学习率。在迁移至 `Ray RLlib` 时，应保持相同的纪律——**禁用 `MeanStdFilter` Connector**，或仅在外部对物理量做固定静态尺度缩放。

---

## 3. Gymnasium Wrapper 映射：`UnitreeG1MuJoCoArena` → `MujocoBipedGymEnv`

`algorithms/03_rllib_ppo_compare/mujoco_biped_gym_env.py` 将只读考场 `src/envs/g1_mujoco_arena.py`（`obs_mode="student_122"`）映射为完全符合 `gymnasium==1.2.1` 与 Ray RLlib 规范的标准 `Env`：

### 3.1 观测空间（122 维零特权真实传感器）

| 索引区间 | 维度 | 物理含义 | 来源字段 (`g1_mujoco_arena.py`) | 备注 |
| :---: | :---: | :--- | :--- | :--- |
| `[0:3]` | 3 | 机身角速度 `ang_vel_body` | `data.qvel[3:6]` | 剔除特权 `base_lin_vel` |
| `[3:6]` | 3 | 投影重力 `proj_grav` | `_quat_rotate_inverse(quat, [0,0,-1])` | 理想直立为 `[0, 0, -1]` |
| `[6:9]` | 3 | 速度指令 `cmd_vel` | `[vx, vy, vyaw]` | 默认范围 `vx∈[0.2,0.8]` |
| `[9:46]` | 37 | 关节相对位置 `q_rel` | `q_37 - ISAAC_G1_37_DEFAULT_POS` | 已通过 `ISAAC37_TO_MJ_NAME` 对齐 |
| `[46:83]` | 37 | 关节角速度 `dq_37` | `data.qvel[mj_dof_adr]` | PhysX 37 关节顺序 |
| `[83:120]` | 37 | 上一控制步动作 `last_action` | `self.last_action` | 裁剪范围 `[-10.0, 10.0]` |
| `[120:122]` | 2 | 周期步态时钟 `[sin(φ), cos(φ)]` | `gait_period = 0.8s` | 与 `control_dt = 0.02s` 同步 |

### 3.2 物理步进与终止语义映射

- **控制步长对齐**：`sim_dt=0.0025s`、`decimation=8`（50 Hz 控制频率，对齐 `PITFALLS.md E5`，防止 G1 轻质指节因无 `armature` 发生 `QACC NaN` 数值发散）。
- **`terminated` vs `truncated` 拆分**：
  - `terminated = fallen`：当骨盆高度 `< 0.45m` 或躯干倾斜角超过阈值（`proj_grav[2] > -0.5`）时判定真实跌倒终止，PPO **不做**末态价值 bootstrap。
  - `truncated = (not fallen) and (step_idx >= max_episode_steps)`：达到最大回合步数（默认 `1000` 步 = 20 秒）时作为时间截断返回，供 GAE 正确 bootstrap 末态价值。

---

## 4. Config 迁移对照表（`RSL-RL agent.yaml` → `Ray RLlib PPOConfig`）

以下对照以本仓库实际基线 `algorithms/00_baseline_biped_ppo/runs/run_g1_rsl_01/logs/agent.yaml` 为基准：

| 参数语义 | `RSL-RL` (`agent.yaml`) | `Ray RLlib` (`PPOConfig`) | 迁移说明与避坑提示 |
| :--- | :--- | :--- | :--- |
| **并行采集规模** | `num_envs: 512` + `num_steps_per_env: 24` (= 12,288) | `env_runners(num_env_runners=4)` + `train_batch_size=4096` | CPU Worker 受限，单轮批量从 12,288 适当下调至 4,096 以加快迭代响应 |
| **小批量与轮数** | `num_mini_batches: 4`, `num_learning_epochs: 5` | `minibatch_size=512`, `num_epochs=5` (`sgd_minibatch_size`, `num_sgd_iter`) | RLlib 直接指定 `minibatch_size`，而非切分份数 |
| **学习率与 KL 调节** | `learning_rate: 0.001`, `schedule: adaptive`, `desired_kl: 0.01` | `lr=0.0005`, `kl_coeff=0.2`, `kl_target=0.01` | RLlib 默认通过惩罚项 `kl_coeff` 调节而非直接改写学习率，CPU 小批量下建议降 `lr` 防震荡 |
| **折扣与 GAE** | `gamma: 0.99`, `lam: 0.95` | `gamma=0.99`, `lambda_=0.95` | 注意 RLlib 中字段名为 `lambda_`（带下划线） |
| **PPO 裁剪** | `clip_param: 0.2`, `use_clipped_value_loss: true` | `clip_param=0.2`, `vf_clip_param=10.0` | RLlib 默认开启独立 Critic 裁剪阈值 `vf_clip_param`，随奖励量级同步缩放 |
| **价值/熵系数** | `value_loss_coef: 1.0`, `entropy_coef: 0.008` | `vf_loss_coeff=1.0`, `entropy_coeff=0.008` | 注意拼写差异：`coef` vs `coeff` |
| **梯度裁剪** | `max_grad_norm: 1.0` | `grad_clip=1.0` | 防止早期跌倒梯度爆炸 |
| **网络结构与激活** | `actor_hidden_dims: [256, 128, 128]`, `activation: elu` | `model_config={"fcnet_hiddens": [256, 128, 128], "fcnet_activation": "elu", "vf_share_layers": False}` | **必须显式设 `vf_share_layers=False`**，对齐 RSL-RL 独立 Actor/Critic 主干 |
| **观测归一化** | `actor_obs_normalization: false` | 禁用 `MeanStdFilter` Connector | 对齐 `PITFALLS.md R2`，防止早期短回合分布漂移 |

---

## 5. 与 `isaacsim 5.1.0` 共存的安全安装指南

由于本机 `biped` Conda 环境同时承载 `isaacsim 5.1.0`、`IsaacLab v2.3.2` 与 `torch 2.7.0+cu128`，直接执行 `pip install ray[rllib]` 存在极高风险（可能将 `numpy 1.26.0` 升级至 `2.x` 或改写 `packaging` / `pillow` / `torch` 导致 IsaacSim 启动崩溃）。

请务必使用配套的隔离安装脚本（内部动态生成 `constraints.txt` 锁死四大核心依赖）：

```bash
# 1. 只读预检当前 biped 环境依赖状态（绝不执行 pip install）
bash algorithms/03_rllib_ppo_compare/install_rllib_safe.sh --check-only

# 2. 确认无后台 pip 任务后，使用 constraints.txt 安全安装 ray[rllib]
bash algorithms/03_rllib_ppo_compare/install_rllib_safe.sh
```

脚本内强制锁定的约束清单（锁定 `ray==2.52.1` 本体 + RLlib 运行时辅包，规避 `ray[rllib]` extra 在 `2.52.1` 锁死 `gymnasium==1.1.1` 与 `2.53+` 要求 `packaging>=24.2` 的夹缝冲突，确保 `isaacsim 5.1.0` 与 `isaaclab 0.54.2` 零破坏）：
```text
torch==2.7.0+cu128
numpy==1.26.0
pillow==11.3.0
packaging==23.0
gymnasium==1.2.1
```

### 同机实测对照摘要 (`run_g1_rllib_01`, Ray 2.52.1 New API Stack)
- **采样吞吐**：4 个 `SingleAgentEnvRunner` CPU 进程运行 G1 `student_122` 考场，20 轮合计 `81,920` 步耗时 `75.24s`（其中 Actor 冷启动 `13.88s`），实测平均吞吐 **1,387 steps/s**（峰值 **1,453 steps/s**），而单进程冒烟模式（`workers=0, batch=256`）均值 **334 steps/s**（峰值 **388 steps/s**）。
- **收敛与适用性**：8.2 万步处 `ep_len` 为 `11.2~14.7`、`reward` 为 `-12.39 ~ -14.03`，与同架构 GPU 张量化 RSL-RL（稳态 `7,958 steps/s`、5.74× 吞吐优势）量化验证了“单机选 RSL-RL、多机/标准 Gym 横向对照选 Ray RLlib”的工程选型依据。

---

## 6. 选型决策建议与常用命令

- **何时选 `RSL-RL`**：单机 RTX 4070S / 多卡 GPU 跑大规模物理并行训练（100 万~1000 万步量级）、需要非对称 Teacher-Student 特权网络、追求低成本高 FPS。
- **何时选 `Ray RLlib`**：需要对比标准 Gym/MuJoCo CPU 仿真基准、多机异构集群横向扩展（Multi-Node CPU Workers）、或复用 RLlib 内置算法家族（IMPALA / APPO / SAC 等）进行对照实验。

### 快速验证命令
```bash
# 验证标准 Gymnasium 环境封装 (20 步无报错)
bash tools/run_in_sim.sh algorithms/03_rllib_ppo_compare/mujoco_biped_gym_env.py

# 运行 Ray RLlib PPO 冒烟或吞吐对比（未装 ray 时自动优雅降级）
bash algorithms/03_rllib_ppo_compare/run_train.sh --smoke
bash algorithms/03_rllib_ppo_compare/run_train.sh --run_id run_g1_rllib_01 --max_iterations 20 --num_workers 4
```
