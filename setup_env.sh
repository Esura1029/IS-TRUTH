#!/usr/bin/env bash
# Is Truth — 服务器环境搭建脚本
# 请在配备 RTX 4090 的服务器上执行（本机无 GPU，不要在本机运行）：
#   bash setup_env.sh
set -euo pipefail

ENV_NAME="${ENV_NAME:-istruth}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
CUDA_TAG="${CUDA_TAG:-cu121}"   # 按服务器 CUDA 版本可改为 cu118 / cu124
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ">>> 项目目录: $PROJECT_DIR"
echo ">>> 环境名称: $ENV_NAME (python $PYTHON_VERSION), CUDA wheel: $CUDA_TAG"

# ---------- 1. 创建/激活环境 ----------
if command -v conda >/dev/null 2>&1; then
    if conda env list | grep -Eq "^${ENV_NAME}[[:space:]]"; then
        echo ">>> conda 环境已存在，跳过创建"
    else
        conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
    fi
    # shellcheck disable=SC1091
    eval "$(conda shell.bash hook)"
    conda activate "$ENV_NAME"
else
    echo ">>> 未检测到 conda，改用 python -m venv"
    "python$PYTHON_VERSION" -m venv "$PROJECT_DIR/.venv"
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.venv/bin/activate"
fi

# ---------- 2. 安装依赖 ----------
python -m pip install --upgrade pip
echo ">>> 安装 PyTorch (CUDA: $CUDA_TAG)"
python -m pip install --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" torch

echo ">>> 安装其余依赖"
python -m pip install -r "$PROJECT_DIR/requirements.txt"

# ---------- 3. 验证 ----------
echo ">>> 环境自检"
python "$PROJECT_DIR/scripts/check_env.py"

echo ">>> 完成。"
echo "    激活环境: conda activate $ENV_NAME  (或 source $PROJECT_DIR/.venv/bin/activate)"
echo "    锁定版本: pip freeze > $PROJECT_DIR/requirements.lock.txt"
echo "    冒烟测试: python $PROJECT_DIR/scripts/smoke_test.py"
