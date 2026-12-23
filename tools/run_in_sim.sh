#!/bin/bash
# Biped Sim2Sim 专用 Conda 环境执行器
set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate biped
python "$@"
