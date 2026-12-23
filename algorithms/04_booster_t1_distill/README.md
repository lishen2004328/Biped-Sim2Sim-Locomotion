# 04_booster_t1_distill｜Booster T1 官方 12-DoF 资产接入 + 47 维零特权非对称蒸馏

- **相比基线核心改动**: 接入 `BoosterRobotics/booster_gym` 官方 Booster T1 12-DoF URDF/MJCF 资产（通过 IsaacLab `UrdfFileCfg` 导入并锁定 12 维下肢关节显式顺序），构建 74 维 Teacher -> 47 维零特权 Student 在线 DAgger 蒸馏，结合周期步态相位参考奖励、平滑惩罚与强域随机化，并在 `src/envs/t1_mujoco_arena.py` 中完成官方 MuJoCo Sim-to-Sim 100-Trials 抗扰盲测。

## 关键对齐规格

| 项目 | 规格 |
| :--- | :--- |
| **资产来源** | `BoosterRobotics/booster_gym` (`resources/T1/T1_locomotion.{urdf,xml}` + `meshes/*.STL`) |
| **自由度与关节顺序** | 12-DoF 下肢关节 (`Left/Right` × `Hip_Pitch/Roll/Yaw`, `Knee_Pitch`, `Ankle_Pitch/Roll`)，IsaacLab `preserve_order=True` 严格对齐 MuJoCo |
| **Student 零特权观测 (47 维)** | `base_ang_vel(3)` + `projected_gravity(3)` + `cmd_vel(3)` + `joint_pos_rel(12)` + `joint_vel_rel(12)` + `last_action(12)` + `gait_phase(2)` |
| **Teacher 特权观测 (27 维)** | `base_lin_vel(3)` + `height_scan(16)` + `foot_contact_forces(6)` + `phys_params(2)`（总计 74 维） |
| **PD 增益 (Kp / Kd)** | Hip: `200 / 5` · Knee: `200 / 5` · Ankle: `50 / 1` · `action_scale=0.5` · `armature=0.01` |

## 常用运行命令

```bash
# Stage 2: 训练 Teacher PPO + Student DAgger 蒸馏并导出 t1_student_policy.onnx
bash algorithms/04_booster_t1_distill/run_train.sh --run_id run_t1_distill_01

# Stage 3: 在官方 Booster T1 MuJoCo 考场执行 100-Trials × 3 Seeds 盲测
bash algorithms/04_booster_t1_distill/run_eval.sh --run_id run_t1_distill_01
```