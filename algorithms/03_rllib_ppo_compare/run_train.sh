#!/bin/bash
# ==============================================================================
# 03_rllib_ppo_compare 启动脚本
# 注意：本实验运行在 CPU MuJoCo + Ray RLlib，严禁调用 kill_zombie_sim.sh，
#       以免误杀正在 RTX 4070S 上运行的 IsaacLab 后台训练进程。
# ==============================================================================
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

echo "============================================================================"
echo "[对比实验启动] 03_rllib_ppo_compare｜Ray RLlib CPU-Worker PPO"
echo "               安全模式：不触碰 GPU 后台进程、不运行 IsaacLab"
echo "============================================================================"

bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/03_rllib_ppo_compare/train_rllib_ppo.py" "$@"
