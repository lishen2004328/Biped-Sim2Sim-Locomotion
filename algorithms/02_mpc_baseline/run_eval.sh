#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
echo "[Stage 3] 执行 Unitree G1 官方 MuJoCo QP-MPC 100-Trials 抗扰盲测..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/02_mpc_baseline/eval_mpc.py" "$@"