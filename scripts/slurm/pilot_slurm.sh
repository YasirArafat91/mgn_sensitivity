#!/usr/bin/env bash
# =============================================================================
# scripts/slurm/pilot_slurm.sh
# Slurm wrapper for the pilot (sanity-check) run.
#
# Runs a single configuration:
#   dataset=airfoil | k=6 | seed=0 | 10,000 steps  (~5 min on GPU)
#
# On success, creates:
#   results/connectivity/knn_k6_airfoil/seed0/history.json
#   results/connectivity/knn_k6_airfoil/seed0/graph_stats.json
#   results/connectivity/knn_k6_airfoil/seed0/checkpoint_final.pt
#
# Usage:
#   sbatch scripts/slurm/pilot_slurm.sh
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/pilot_slurm_<jobid>.log
#
# Overrides (pass as env vars):
#   DATASET=cylinder_flow K=9 SEED=1 sbatch scripts/slurm/pilot_slurm.sh
#   DATASET=deforming_plate           sbatch scripts/slurm/pilot_slurm.sh
#
# Prerequisites:
#   - conda environment 'mgn_sensitivity' must be set up first:
#       sbatch scripts/slurm/setup_slurm.sh
# =============================================================================

#SBATCH --job-name=mgn_pilot
#SBATCH --output=logs/pilot_slurm_%j.log
#SBATCH --error=logs/pilot_slurm_%j.log
#SBATCH --time=00:30:00
#SBATCH --partition=quad_rtx_8000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL


set -euo pipefail
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-/home/cril/arafat/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${CONDA_BASE}/envs/${ENV_NAME}/bin/python"

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

# ---------------------------------------------------------------------------
# Run parameters — override via env vars at sbatch time
# ---------------------------------------------------------------------------
DATASET="${DATASET:-airfoil}"
K="${K:-6}"
SEED="${SEED:-0}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
DEVICE="${DEVICE:-cuda}"
SAVE_EVERY="${SAVE_EVERY:-2000}"
MAX_TRAJECTORIES="${MAX_TRAJECTORIES:-50}"

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo "  MeshGraphNet — Pilot Run (Slurm)"
echo "  node         : $(hostname)"
echo "  job id       : ${SLURM_JOB_ID:-local}"
echo "  project root : ${PROJECT_ROOT}"
echo "  conda env    : ${ENV_NAME}"
echo "  python       : ${PYTHON}"
echo "  dataset      : ${DATASET}"
echo "  k            : ${K}"
echo "  seed         : ${SEED}"
echo "  total_steps  : ${TOTAL_STEPS}"
echo "  save_every   : ${SAVE_EVERY}"
echo "  device       : ${DEVICE}"
echo "  max_trajs    : ${MAX_TRAJECTORIES}"
echo "  started      : $(date)"
echo "============================================================"
echo ""

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
if [ ! -f "${PYTHON}" ]; then
    echo "ERROR: Python not found at ${PYTHON}" >&2
    echo "       Run 'sbatch scripts/slurm/setup_slurm.sh' first." >&2
    exit 1
fi

if [ ! -d "${PROJECT_ROOT}/data" ]; then
    echo "ERROR: data/ directory not found at ${PROJECT_ROOT}/data" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# GPU info
# ---------------------------------------------------------------------------
echo "  GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader 2>/dev/null || echo "  (nvidia-smi not available)"
echo ""

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
cd "${PROJECT_ROOT}"

"${PYTHON}" scripts/run_connectivity.py \
    --data_dir          data/ \
    --results_dir       results/connectivity \
    --base_config       configs/base.yaml \
    --model_module      src.model \
    --dataset           "${DATASET}" \
    --k                 "${K}" \
    --seed              "${SEED}" \
    --total_steps       "${TOTAL_STEPS}" \
    --save_every        "${SAVE_EVERY}" \
    --device            "${DEVICE}" \
    --max_trajectories  "${MAX_TRAJECTORIES}"

# ---------------------------------------------------------------------------
# Check result
# ---------------------------------------------------------------------------
RESULT="results/connectivity/knn_k${K}_${DATASET}/seed${SEED}/history.json"

echo ""
echo "============================================================"
if [ -f "${PROJECT_ROOT}/${RESULT}" ]; then
    echo "  Pilot PASSED at $(date)"
    echo "  Result : ${RESULT}"
    echo ""
    echo "  Next: run the full sweep."
    echo "    sbatch scripts/slurm/run_slurm.sh"
else
    echo "  Pilot FAILED at $(date)"
    echo "  Expected : ${PROJECT_ROOT}/${RESULT}"
    echo "  Check log: logs/pilot_slurm_${SLURM_JOB_ID:-*}.log"
    exit 1
fi
echo "============================================================"