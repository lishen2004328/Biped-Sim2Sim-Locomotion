#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 3] 执行 05_g1_12dof_aligned_distill G1 同源 12-DoF MuJoCo 100-Trials 盲测..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/05_g1_12dof_aligned_distill/eval_g1_12dof_sim2sim.py" "$@"
echo "[Stage 5] 导出 IEEE LaTeX 评测对比表格..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/tools/plot/export_latex_table.py"
