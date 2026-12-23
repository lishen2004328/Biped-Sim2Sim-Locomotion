#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"

if [ "$1" = "--smoke-only" ]; then
    echo "[Stage 1] 执行冒烟验证连通性..."
    bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/00_baseline_biped_ppo/test_smoke.py"
    exit 0
fi

echo "[Stage 2] 启动 IsaacLab Unitree G1 + RSL-RL 无头训练..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/00_baseline_biped_ppo/train_isaac_rsl.py" "$@"
