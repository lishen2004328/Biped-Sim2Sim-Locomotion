#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 3] 编译 C++ 安全护盾并执行 09_skydive_rua_brain 消融盲测..."
bash "$ROOT_DIR/algorithms/06_sim2real_hardened/cpp_safety_guard/build.sh"
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/09_skydive_rua_brain/eval_rua_benchmark.py" "$@"
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/tools/plot/export_latex_table.py"
