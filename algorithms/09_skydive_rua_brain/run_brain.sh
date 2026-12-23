#!/bin/bash
set -e
MODE="${1:-pyrua}"
ALGO_DIR="$(cd "$(dirname "$0")" && pwd)"
source /root/miniconda3/etc/profile.d/conda.sh
if [ "$MODE" = "freefall" ]; then
  conda run --no-capture-output -n rua python "$ALGO_DIR/freefall_brain_client.py" "${@:2}"
elif [ "$MODE" = "pyrua" ]; then
  conda run --no-capture-output -n rua python "$ALGO_DIR/pyrua_lean_brain_client.py" "${@:2}"
elif [ "$MODE" = "mock" ]; then
  conda run --no-capture-output -n rua python "$ALGO_DIR/test_dual_brains_mock.py"
else
  echo "用法: bash run_brain.sh [pyrua|freefall|mock] [额外参数...]"
  exit 1
fi
