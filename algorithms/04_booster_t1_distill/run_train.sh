#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 2] 启动 04_booster_t1_distill Booster T1 两阶段特权蒸馏训练..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/04_booster_t1_distill/train_t1_distill.py" "$@"