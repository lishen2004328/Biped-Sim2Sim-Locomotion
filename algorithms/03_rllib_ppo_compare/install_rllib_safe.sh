#!/bin/bash
# ==============================================================================
# Ray RLlib 安全隔离安装脚本 (专用于 biped Conda 环境)
# 作用：通过 constraints.txt 锁死 torch / numpy / pillow / packaging 精确版本，
#       防止 pip 自动升级依赖从而破坏 isaacsim 5.1.0 与 isaaclab。
# 注意：本脚本支持 --check-only 仅检测依赖状态，不执行任何安装。
# ==============================================================================
set -euo pipefail

CHECK_ONLY=false
FORCE_INSTALL=false
for arg in "$@"; do
    case "$arg" in
        --check-only) CHECK_ONLY=true ;;
        --force) FORCE_INSTALL=true ;;
        *)
            echo "[警告] 未知参数: $arg（支持参数: --check-only | --force）"
            ;;
    esac
done

echo "============================================================================"
echo "[环境检查] 03_rllib_ppo_compare Ray RLlib 安全安装器"
echo "           约束目标: 保护 isaacsim 5.1.0 / isaaclab 关键依赖版本不漂移"
echo "============================================================================"

# 若尚未激活 biped 环境，自动加载 Conda 并切换
if [ "${CONDA_DEFAULT_ENV:-}" != "biped" ]; then
    if [ -f "/root/miniconda3/etc/profile.d/conda.sh" ]; then
        # shellcheck disable=SC1091
        source /root/miniconda3/etc/profile.d/conda.sh
        conda activate biped
    else
        echo "[错误] 未检测到 /root/miniconda3/etc/profile.d/conda.sh，请先手动激活 biped 环境。"
        exit 1
    fi
fi

# 检查当前基础依赖与 ray[rllib] 安装状态
set +e
python - <<'PY'
import importlib
import sys

core_pkgs = [
    ("torch", "2.7.0+cu128"),
    ("numpy", "1.26.0"),
    ("PIL", "11.3.0"),
    ("packaging", "23.0"),
]
print(f"[当前环境] Python {sys.version.split()[0]}")
for mod_name, expected in core_pkgs:
    try:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "未知")
        tag = "OK" if ver == expected else f"注意(期望 {expected})"
        print(f"  - {mod_name:<10s}: {ver} [{tag}]")
    except ImportError:
        print(f"  - {mod_name:<10s}: 未安装 [警告]")

try:
    import ray
    from ray.rllib.algorithms.ppo import PPOConfig  # noqa: F401
    print(f"  - ray[rllib]: {ray.__version__} [已就绪]")
    sys.exit(0)
except ImportError as exc:
    print(f"  - ray[rllib]: 未安装或组件缺失 ({exc})")
    sys.exit(10)
PY
RAY_STATUS=$?
set -e

if [ "$RAY_STATUS" -eq 0 ] && [ "$FORCE_INSTALL" = false ]; then
    echo "[跳过安装] 检测到 ray[rllib] 已就绪，无需重复安装。"
    exit 0
fi

if [ "$CHECK_ONLY" = true ]; then
    echo "[仅检测模式] 当前未安装 ray[rllib]。请先确认无并发 pip 任务后，去掉 --check-only 执行安装。"
    exit 0
fi

# 生成强约束 constraints.txt，严防 pip 覆盖 torch / numpy / pillow / packaging
CONSTRAINTS_FILE="$(mktemp /tmp/rllib_constraints.XXXXXX.txt)"
trap 'rm -f "$CONSTRAINTS_FILE"' EXIT

cat <<'EOF' > "$CONSTRAINTS_FILE"
# 锁定 IsaacSim 5.1.0 / IsaacLab 敏感依赖，禁止 Ray 安装过程自动升降级
torch==2.7.0+cu128
numpy==1.26.0
pillow==11.3.0
packaging==23.0
gymnasium==1.2.1
scipy==1.15.3
onnxruntime==1.21.1
onnx==1.23.2
mujoco==3.3.7
setuptools==80.10.2
EOF

echo "----------------------------------------------------------------------------"
echo "[安全约束清单] ($CONSTRAINTS_FILE):"
cat "$CONSTRAINTS_FILE"
echo "----------------------------------------------------------------------------"
echo "[预检解析] 执行 pip install --dry-run 验证依赖兼容性 (ray==2.52.1 + RLlib 辅包，规避 gymnasium/packaging 夹缝冲突)..."
RLLIB_PKGS=(
    "ray==2.52.1"
    "dm-tree"
    "lz4"
    "ormsgpack==1.7.0"
    "pandas<2.3.0"
    "pyarrow<19.0.0"
    "tensorboardX>=1.9"
)

pip install --dry-run \
    --no-cache-dir \
    -c "$CONSTRAINTS_FILE" \
    "${RLLIB_PKGS[@]}" > /dev/null

echo "[开始安装] 执行: pip install --no-cache-dir -c <constraints.txt> ${RLLIB_PKGS[*]}"

pip install --no-cache-dir \
    -c "$CONSTRAINTS_FILE" \
    "${RLLIB_PKGS[@]}"

echo "----------------------------------------------------------------------------"
echo "[安装后校验] 验证核心依赖未被破坏且 RLlib 可正常导入..."
python - <<'PY'
import packaging
import PIL
import numpy
import torch
import ray
from ray.rllib.algorithms.ppo import PPOConfig

assert torch.__version__ == "2.7.0+cu128", f"torch 版本漂移: {torch.__version__}"
assert numpy.__version__ == "1.26.0", f"numpy 版本漂移: {numpy.__version__}"
assert PIL.__version__ == "11.3.0", f"pillow 版本漂移: {PIL.__version__}"
assert packaging.__version__ == "23.0", f"packaging 版本漂移: {packaging.__version__}"
_ = PPOConfig()
print(f"[校验通过] ray={ray.__version__}, torch={torch.__version__}, numpy={numpy.__version__}, pillow={PIL.__version__}, packaging={packaging.__version__}")
PY
echo "============================================================================"
