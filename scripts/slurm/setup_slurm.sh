#!/usr/bin/env bash
# =============================================================================
# scripts/slurm/setup_slurm.sh
# One-time environment setup job for HPC clusters (offline, no internet).
#
# Creates the conda environment 'mgn_sensitivity' and installs all packages
# from the bundled local_repository/ directory — no PyPI access required.
#
# Usage:
#   sbatch scripts/slurm/setup_slurm.sh
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/setup_slurm_<jobid>.log
#
# Prerequisites:
#   - local_repository/   wheel files (pip download -r requirements.txt -d local_repository/)
#   - conda_packages/     conda pkg files (python-3.11, pip, python_abi)
#   - requirements.txt    pinned versions (pip freeze output)
#   - conda available on the cluster (adjust CONDA_BASE below if needed)
#
# After this job completes, run the pilot:
#   sbatch scripts/slurm/pilot_slurm.sh
# =============================================================================

#SBATCH --job-name=mgn_env_setup
#SBATCH --output=logs/setup_slurm_%j.log
#SBATCH --error=logs/setup_slurm_%j.log
#SBATCH --time=00:30:00
#SBATCH --partition=core_C
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --mail-type=END,FAIL


set -euo pipefail

# ---------------------------------------------------------------------------
# Paths — adjust CONDA_BASE if conda is installed elsewhere on the cluster
# ---------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-/home/cril/arafat/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOCAL_REPO="${PROJECT_ROOT}/local_repository"
LOCAL_CONDA_PKGS="${PROJECT_ROOT}/conda_packages"
REQUIREMENTS="${PROJECT_ROOT}/requirements.txt"

CONDA="${CONDA_BASE}/bin/conda"
ENV_DIR="${CONDA_BASE}/envs/${ENV_NAME}"
PYTHON="${ENV_DIR}/bin/python"

mkdir -p "${PROJECT_ROOT}/logs"

echo "============================================================"
echo "  MeshGraphNet — Offline Environment Setup"
echo "  node         : $(hostname)"
echo "  job id       : ${SLURM_JOB_ID:-local}"
echo "  project root : ${PROJECT_ROOT}"
echo "  conda env    : ${ENV_NAME}"
echo "  python       : ${PYTHON_VERSION}"
echo "  local repo   : ${LOCAL_REPO}"
echo "  conda pkgs   : ${LOCAL_CONDA_PKGS}"
echo "  requirements : ${REQUIREMENTS}"
echo "  started      : $(date)"
echo "============================================================"

cd "${PROJECT_ROOT}"

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
if [ ! -d "${LOCAL_REPO}" ]; then
    echo "ERROR: local_repository/ not found at ${LOCAL_REPO}" >&2
    exit 1
fi

if [ ! -d "${LOCAL_CONDA_PKGS}" ]; then
    echo "ERROR: conda_packages/ not found at ${LOCAL_CONDA_PKGS}" >&2
    exit 1
fi

if [ ! -f "${REQUIREMENTS}" ]; then
    echo "ERROR: requirements.txt not found at ${REQUIREMENTS}" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Initialise conda for this shell session
# ---------------------------------------------------------------------------
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# ---------------------------------------------------------------------------
# [1/4] Create a clean conda environment from bundled conda_packages/
# ---------------------------------------------------------------------------
echo ""
echo "[1/4] Creating conda environment '${ENV_NAME}' (Python ${PYTHON_VERSION})..."

# Copy bundled conda packages into the conda cache
echo "  Copying conda packages to cache..."
cp -n "${LOCAL_CONDA_PKGS}"/* "${CONDA_BASE}/pkgs/" 2>/dev/null || true

if [ -d "${ENV_DIR}" ]; then
    echo "  Removing existing environment..."
    conda deactivate 2>/dev/null || true
    "${CONDA}" env remove -n "${ENV_NAME}" -y
fi

"${CONDA}" create -y --offline \
    --override-channels \
    -c "file://${CONDA_BASE}/pkgs" \
    -n "${ENV_NAME}" python="${PYTHON_VERSION}" pip

echo "  Environment created: ${ENV_DIR}"

# ---------------------------------------------------------------------------
# [2/4] Upgrade pip from local_repository
# ---------------------------------------------------------------------------
echo ""
echo "[2/4] Upgrading pip from local_repository..."

"${PYTHON}" -m pip install \
    --no-index \
    --find-links="${LOCAL_REPO}" \
    --upgrade pip

# ---------------------------------------------------------------------------
# [3/4] Install all requirements from local_repository (no internet)
# ---------------------------------------------------------------------------
echo ""
echo "[3/4] Installing requirements from local_repository (offline)..."

"${PYTHON}" -m pip install \
    --no-index \
    --find-links="${LOCAL_REPO}" \
    -r "${REQUIREMENTS}"

echo "  All packages installed."

# ---------------------------------------------------------------------------
# [4/4] Verify key imports
# ---------------------------------------------------------------------------
echo ""
echo "[4/4] Verifying installation..."

"${PYTHON}" - <<'PYEOF'
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import torch
print(f"  torch        : {torch.__version__}")
print(f"  torch CUDA   : {torch.version.cuda}")
print(f"  CUDA avail   : {torch.cuda.is_available()}")

import tensorflow as tf
print(f"  tensorflow   : {tf.__version__}")

import numpy, scipy, pandas, yaml, matplotlib
print(f"  numpy        : {numpy.__version__}")
print(f"  scipy        : {scipy.__version__}")
print(f"  pandas       : {pandas.__version__}")

import sys
sys.path.insert(0, ".")
from src.graph_builder import GraphBuilder
from src.train import Trainer
from src.evaluate import CostTracker
print("  src imports  : OK")
PYEOF

echo ""
echo "============================================================"
echo "  Setup complete at $(date)"
echo ""
echo "  Activate env:"
echo "    conda activate ${ENV_NAME}"
echo ""
echo "  Run the pilot:"
echo "    sbatch scripts/slurm/pilot_slurm.sh"
echo "============================================================"