#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 3] 编译/校验 C++ 安全护盾并执行 06_sim2real_hardened 标准盲测 + 真机恶劣考场对比..."
bash "$ROOT_DIR/algorithms/06_sim2real_hardened/cpp_safety_guard/build.sh"
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/06_sim2real_hardened/eval_sim2real_stress.py" "$@"
echo "[Stage 5] 导出 IEEE LaTeX 评测对比表格..."
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/tools/plot/export_latex_table.py"
