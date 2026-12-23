#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 3] 执行 Unitree G1 官方 MuJoCo 100-Trials Sim-to-Sim 抗扰盲测..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/00_baseline_biped_ppo/eval_g1_sim2sim.py" "$@"
echo "[Stage 5] 导出 IEEE LaTeX 评测表格..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/tools/plot/export_latex_table.py"
