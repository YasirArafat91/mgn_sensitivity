#!/usr/bin/env bash
# =============================================================================
# scripts/slurm/run_slurm.sh
# Step 2b — Parallel Slurm job array for HPC clusters.
#
# Submits all 60 runs as a Slurm array (one GPU per task).
# Reduces wall time from ~12 hrs (sequential) to ~1 hr (parallel).
#
# Slurm array mapping:
#   task 0–59  →  (k_idx, dataset_idx, seed)
#   k values   : 3, 6, 9, 12, 16                                      (5 values)
#   datasets   : airfoil, cylinder_flow, flag_simple, deforming_plate (4 datasets)
#   seeds      : 0, 1, 2                                              (3 seeds)
#   formula    : task = seed + 3*(dataset_idx + 4*k_idx)
#
# Usage:
#   sbatch scripts/slurm/run_slurm.sh
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/run_slurm_<jobid>_<taskid>.log
#
# Prerequisites:
#   - conda environment 'mgn_sensitivity' must be set up first:
#       sbatch scripts/slurm/setup_slurm.sh
#   - Pilot run passed:
#       sbatch scripts/slurm/pilot_slurm.sh
# =============================================================================

#SBATCH --job-name=mgn_knn_sweep
#SBATCH --array=0-59
#SBATCH --output=logs/run_slurm_%A_%a.log
#SBATCH --error=logs/run_slurm_%A_%a.log
#SBATCH --time=48:00:00
#SBATCH --partition=quad_rtx_8000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=your.email@example.com


set -euo pipefail

export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-${HOME}/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${CONDA_BASE}/envs/${ENV_NAME}/bin/python"

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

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

mkdir -p "${PROJECT_ROOT}/logs"

# ---------------------------------------------------------------------------
# Decode Slurm task ID → (k, dataset, seed)
# Layout: task = seed + N_SEEDS * (dataset_idx + N_DATASETS * k_idx)
# ---------------------------------------------------------------------------
K_VALUES=(3 6 9 12 16)
DATASETS=("airfoil" "cylinder_flow" "flag_simple" "deforming_plate")
SEEDS=(0 1 2)

N_DS=${#DATASETS[@]}          # 4
N_S=${#SEEDS[@]}              # 3

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

K_IDX=$(( TASK_ID / (N_DS * N_S) ))
REMAINDER=$(( TASK_ID % (N_DS * N_S) ))
DS_IDX=$(( REMAINDER / N_S ))
SEED_IDX=$(( REMAINDER % N_S ))

K="${K_VALUES[$K_IDX]}"
DATASET="${DATASETS[$DS_IDX]}"
SEED="${SEEDS[$SEED_IDX]}"

TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
SAVE_EVERY="${SAVE_EVERY:-50000}"

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
echo "============================================================"
echo "  MeshGraphNet — KNN Sweep (Slurm Array)"
echo "  task        : ${TASK_ID} / 59"
echo "  node        : $(hostname)"
echo "  job id      : ${SLURM_JOB_ID:-local}"
echo "  project root: ${PROJECT_ROOT}"
echo "  conda env   : ${ENV_NAME}"
echo "  python      : ${PYTHON}"
echo "  dataset     : ${DATASET}"
echo "  k           : ${K}"
echo "  seed        : ${SEED}"
echo "  total_steps : ${TOTAL_STEPS}"
echo "  save_every  : ${SAVE_EVERY}"
echo "  gpu         : ${CUDA_VISIBLE_DEVICES:-not set}"
echo "  started     : $(date)"
echo "============================================================"
echo ""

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
    --data_dir       data/ \
    --results_dir    results/connectivity \
    --base_config    configs/base.yaml \
    --model_module   src.model \
    --dataset        "${DATASET}" \
    --k              "${K}" \
    --seed           "${SEED}" \
    --total_steps    "${TOTAL_STEPS}" \
    --save_every     "${SAVE_EVERY}" \
    --device         cuda

# ---------------------------------------------------------------------------
# Check result
# ---------------------------------------------------------------------------
RESULT="results/connectivity/knn_k${K}_${DATASET}/seed${SEED}/history.json"

echo ""
echo "============================================================"
if [ -f "${PROJECT_ROOT}/${RESULT}" ]; then
    echo "  Task ${TASK_ID} PASSED at $(date)"
    echo "  Result : ${RESULT}"
else
    echo "  Task ${TASK_ID} FAILED at $(date)"
    echo "  Expected : ${PROJECT_ROOT}/${RESULT}"
    echo "  Check log: logs/run_slurm_${SLURM_JOB_ID:-*}_${TASK_ID}.log"
    exit 1
fi
echo "============================================================"