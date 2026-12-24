# Biped Sim2Sim Workspace 工程与科研协作规范 (AGENTS.md)

> [!CRITICAL]
> **【最高工程执行红线】**
> 1. **严禁根目录污染**：根目录仅保留 `AGENTS.md`、`README.md`、`web_monitor.py`、`monitor.html` 与 `.gitignore`；脚本归入 `scripts/` 或 `tools/`。
> 2. **算法是一等公民**：所有算法（如 `00_baseline_biped_ppo`、`01_teacher_student_distill`）均自包含在 `algorithms/<algo_id>/` 下，实验产物强制收拢于 `algorithms/<algo_id>/runs/<run_id>/`。
> 3. **黄金考场防篡改**：`src/envs/` 为基准只读考场（含 MuJoCo Sim-to-Sim 抗扰考场），严禁为适配单个算法魔改物理参数。
> 4. **前置显存防守**：训练/评测前必须调用 `tools/manage/kill_zombie_sim.sh`。
> 5. **学术真实性与多种子**：最终结论基于 100 Trials 蒙特卡洛推力抗扰测试，跨 3 个随机种子汇报均值与方差（$\mu \pm \sigma$）。
> 6. **中文差异标注**：每个算法与 Run 必须在 `config.yaml`、`run_meta.json` 和启动横幅中用简体中文标注相对基线的唯一核心改动。
> 7. **LLM Wiki 同步沉淀**：每次重要架构改造、Bug 修复或 100 Trials 盲测收官后，增量更新 `docs/wiki/`。
> 8. **视频中文命名规范**：以后所有新生成/重录的演示与对比视频，**文件名称必须使用简练简体中文概括对应算法与核心改动**（格式如 `<序号>_<场景>_<算法或改动简述>.mp4`，例如 `09_复合热切_入楼偏航门控±6度对比.mp4`），避免纯英文缩写导致无法辨识；如需在画面内叠加中文文字，可复用 `tools/plot/zh_overlay.py`。

---

## 1. 标准目录拓扑

```text
D:\Biped_Sim2Sim_Workspace\
├── AGENTS.md
├── README.md
├── web_monitor.py                   # 8089 端口监控大屏
├── monitor.html
├── src/
│   ├── envs/                        # 【只读】双足规格与 MuJoCo 跨域考场
│   ├── models/                      # 公共网络构件 (Teacher-Student MLP/Encoder)
│   └── core/                        # ONNX 导出与推理校验器
├── algorithms/
│   └── 00_baseline_biped_ppo/       # 算法 00：非对称 Teacher-Student PPO 基线
├── scripts/                         # train / eval 流水线脚本
├── tools/                           # run_in_sim.sh, manage/, plot/
└── docs/wiki/                       # INDEX, TIMELINE, PITFALLS, LESSONS
```

## 2. 六阶段放行准则

| 阶段 | 命令 | 放行准则 |
| :--- | :--- | :--- |
| **Stage 1 冒烟** | `bash tools/run_in_sim.sh algorithms/<id>/test_smoke.py` | 前向/反向无 NaN、ONNX 导出数值误差 $< 10^{-5}$、MuJoCo 步进正常 |
| **Stage 2 训练** | `bash algorithms/<id>/run_train.sh` | 前置 GPU Guard、支持断点续训、实时写入 `metrics.csv` |
| **Stage 3 盲测** | `bash algorithms/<id>/run_eval.sh` | 跑满 100 Trials（推力扰动 + 摩擦/负载漂移），生成 `benchmark_results.json` |
| **Stage 4 大屏** | `bash tools/run_in_sim.sh web_monitor.py` | 8089 端口实时呈现算法/Run 切换与抗跌倒指标 |
| **Stage 5 导出** | `bash tools/run_in_sim.sh tools/plot/export_latex_table.py` | 自动导出带粗体最优值的 IEEE LaTeX 表格 |
