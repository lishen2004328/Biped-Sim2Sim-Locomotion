#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 3] 执行 04_booster_t1_distill Booster T1 MuJoCo 100-Trials 盲测..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/04_booster_t1_distill/eval_t1_sim2sim.py" "$@"
echo "[Stage 5] 导出 IEEE LaTeX 评测对比表格..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/tools/plot/export_latex_table.py"