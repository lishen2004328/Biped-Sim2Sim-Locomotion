#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 2] 启动 05_g1_12dof_aligned_distill Unitree G1 同源 12-DoF 特权蒸馏训练..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/05_g1_12dof_aligned_distill/train_g1_12dof_distill.py" "$@"
