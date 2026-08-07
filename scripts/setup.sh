#!/usr/bin/env bash
set -euo pipefail

CONDA_BASE="${CONDA_BASE:-/home/cril/miniconda3}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

TORCH_VERSION="${TORCH_VERSION:-2.4.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.19.1}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.4.1}"
CUDA_TAG="${CUDA_TAG:-cu121}"

echo "============================================================"
echo "  MeshGraphNet — Stable Environment Setup"
echo "  project root : ${PROJECT_ROOT}"
echo "  conda env    : ${ENV_NAME}"
echo "  python       : ${PYTHON_VERSION}"
echo "  torch        : ${TORCH_VERSION}+${CUDA_TAG}"
echo "  torchvision  : ${TORCHVISION_VERSION}+${CUDA_TAG}"
echo "  torchaudio   : ${TORCHAUDIO_VERSION}+${CUDA_TAG}"
echo "  tensorflow   : CPU only"
echo "============================================================"

cd "${PROJECT_ROOT}"

CONDA="${CONDA_BASE}/bin/conda"
ENV_DIR="${CONDA_BASE}/envs/${ENV_NAME}"

if [ -d "${ENV_DIR}" ]; then
    echo "[1/5] Existing environment found. Removing old env..."
    conda deactivate || true
    "${CONDA}" env remove -n "${ENV_NAME}" -y
fi

echo "[1/5] Creating clean conda environment..."
CONDA_NO_PLUGINS=true "${CONDA}" create -y --no-plugins \
    -c conda-forge -n "${ENV_NAME}" python="${PYTHON_VERSION}" pip

PYTHON="${ENV_DIR}/bin/python"
PIP="${ENV_DIR}/bin/pip"

echo "[2/5] Installing stable PyTorch CUDA ${CUDA_TAG}..."
"${PIP}" install --upgrade pip setuptools wheel -q

"${PIP}" install \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}" \
    --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo "[3/5] Installing project dependencies..."
"${PIP}" install \
    "numpy<2.0" \
    "scipy>=1.10,<1.14" \
    "pyyaml>=6.0" \
    "tensorflow-cpu==2.15.1" \
    "tensorboard==2.15.2" \
    "pandas>=2.0,<2.3" \
    "matplotlib>=3.7" \
    "seaborn>=0.12" \
    "tqdm"

echo "[4/5] Removing standalone Triton if present..."
"${PIP}" uninstall -y triton || true

echo "[5/5] Checking installation..."
"${PYTHON}" - <<'PYEOF'
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import torch
print("Torch:", torch.__version__)
print("Torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn(10, device="cuda")
    print("CUDA tensor OK:", x.shape)

import tensorflow as tf
print("TensorFlow:", tf.__version__)

try:
    import triton
    print("WARNING: Triton still installed:", triton.__version__)
except ImportError:
    print("Triton: not installed")

import sys
sys.path.insert(0, ".")
from src.graph_builder import GraphBuilder, graph_stats
from src.evaluate import CostTracker, evaluate_rollout
from src.train import Trainer
print("src imports OK")
PYEOF

echo ""
echo "============================================================"
echo "Setup complete."
echo ""
echo "Activate:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "Recommended before running:"
echo "  export TORCHDYNAMO_DISABLE=1"
echo "  export TORCH_COMPILE_DISABLE=1"
echo ""
echo "Run test:"
echo "  python scripts/run_connectivity.py --data_dir data/ --results_dir results/connectivity --base_config configs/base.yaml --model_module src.model --dataset flag_simple --k 3 --seed 0 --total_steps 10 --save_every 10 --device cuda --max_trajectories 1"
echo "============================================================"