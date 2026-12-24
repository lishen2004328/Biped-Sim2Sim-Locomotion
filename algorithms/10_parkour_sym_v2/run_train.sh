#!/usr/bin/env bash
set -euo pipefail

# 10_parkour_sym_v2 一键正式训练脚本（请确认其他 GPU 任务已结束后再执行）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

bash "${ROOT_DIR}/tools/manage/kill_zombie_sim.sh"

RUN_ID="${1:-run_parkour_sym_v2_1500}"
ITERS="${2:-1500}"
ENVS="${3:-512}"
SEED="${4:-42}"

echo "========================================================================"
echo "[10_parkour_sym_v2] 启动对称版直桥楼梯 v2 训练"
echo "  改动: 左右镜像增强+Mirror Loss | 直桥悬崖楼梯 | wz∈[-0.8,+0.8] | 强偏航追踪"
echo "  Run=${RUN_ID} | Iters=${ITERS} | Envs=${ENVS} | Seed=${SEED}"
echo "========================================================================"

bash "${ROOT_DIR}/tools/run_in_sim.sh" "${SCRIPT_DIR}/train_parkour_sym_v2.py" \
  --run_id "${RUN_ID}" \
  --max_iters "${ITERS}" \
  --num_envs "${ENVS}" \
  --seed "${SEED}"
