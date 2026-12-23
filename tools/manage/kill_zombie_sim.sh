#!/bin/bash
# GPU Watchdog & 僵尸仿真进程清理守护
echo "[GPU Guard] 检查残留 MuJoCo / Isaac Lab 仿真进程..."
ZOMBIE_PIDS=$(ps -ef | grep -E '(isaaclab|isaac-sim|mujoco_eval)' | grep -v -E 'grep|web_monitor|kill_zombie' | awk '{print $2}')

if [ -n "$ZOMBIE_PIDS" ]; then
    echo "[GPU Guard] 清理残留进程: $ZOMBIE_PIDS"
    for PID in $ZOMBIE_PIDS; do
        kill -9 "$PID" 2>/dev/null || true
    done
else
    echo "[GPU Guard] 未发现残留进程。"
fi

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader
fi
