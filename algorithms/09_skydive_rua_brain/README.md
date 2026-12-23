# 09_skydive_rua_brain｜Skydive / RUA 异步大小脑分层演示舱

> **唯一核心改动**：**零重训现有 RL 权重**，通过 **Web 实时画面流（8091 端口） + 异步慢频指令总线（含延迟注入与看门狗兜底） + 余弦平滑双技能路由器**，无痛耦合 **`07_official_asym_ppo`（平地抗推 99.67%）** 与 **`08_parkour_asym_1500`（高楼梯 82.22%）**，直接治好下楼梯走偏掉桥并兼容外部 **Freefall / PyRUA-Lean** 接入。

## 模块结构
- `async_command_bus.py`：线程安全异步慢频指令队列（Wall-Clock 延迟 `0~500ms` + 心跳看门狗超时自动回退安全慢速直行 + 一阶平滑限幅）
- `skill_router.py`：`07` (188D) ↔ `08` (212D) 双技能热切换器（滞回防抖 + `300ms` 余弦交叉淡入混合）
- `visual_centerline_brain.py`：5 Hz 俯视 RGB 图像分割视觉中线纠偏大脑 & 自然语言快捷指令解析
- `rua_sim_server.py` + `dashboard.html`：8091 端口双视角实时 MJPEG 视频流 + REST API（`POST /api/brain_cmd`、`GET /api/frame.jpg`、`GET /api/state`）
- `eval_rua_benchmark.py`：30 Trials × 3 Seeds 消融盲测（纯 08 vs 09 分层闭环 vs `0/150/300/500ms` 大脑延迟压测）
- `render_rua_video.py`：同屏对比视频录制（左：纯 08 无纠偏 vs 右：09 视觉中线纠偏 + 07↔08 双技能热切）

## 快速运行
```bash
# Stage 1 冒烟 + Web 画面流校验
bash tools/run_in_sim.sh algorithms/09_skydive_rua_brain/test_smoke.py
MUJOCO_GL=glfw bash tools/run_in_sim.sh algorithms/09_skydive_rua_brain/rua_sim_server.py --headless_check

# Stage 3 90场定量消融与延迟压测
bash algorithms/09_skydive_rua_brain/run_eval.sh --trials 30 --seeds 42 43 44

# 启动 8091 交互式实时控制台（可直接接 Freefall / PyRUA-Lean）
MUJOCO_GL=glfw bash tools/run_in_sim.sh algorithms/09_skydive_rua_brain/rua_sim_server.py --port 8091

# 真实接入 walidboulanouar/freefall 或 DAGroup-PKU/PyRUA-Lean（先填好 .env.local）
cp algorithms/09_skydive_rua_brain/.env.local.example algorithms/09_skydive_rua_brain/.env.local
bash algorithms/09_skydive_rua_brain/run_brain.sh mock       # 零费用 Mock 双路线全链路自检
bash algorithms/09_skydive_rua_brain/run_brain.sh freefall   # 路线 A：调用 Freefall 官方 OpenAICompatibleProvider 流式引擎
bash algorithms/09_skydive_rua_brain/run_brain.sh pyrua      # 路线 B：调用 PyRUA-Lean 范式 + AST 白名单沙箱控制 robo.*
```
