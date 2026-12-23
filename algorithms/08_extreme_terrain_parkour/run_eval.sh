#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
bash "$ROOT_DIR/tools/manage/kill_zombie_sim.sh"
echo "[Stage 3] 编译 C++ 安全护盾并执行 08_extreme_terrain_parkour 高楼梯+梅花桩双路线评测..."
bash "$ROOT_DIR/algorithms/06_sim2real_hardened/cpp_safety_guard/build.sh"
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/algorithms/08_extreme_terrain_parkour/eval_parkour_sim2sim.py" "$@"
bash "$ROOT_DIR/tools/run_in_sim.sh" "$ROOT_DIR/tools/plot/export_latex_table.py"
