#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 2] 启动 06_sim2real_hardened G1 12-DoF Sim-to-Real 全域加固训练..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/06_sim2real_hardened/train_g1_sim2real.py" "$@"
