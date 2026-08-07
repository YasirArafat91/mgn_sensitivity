#!/usr/bin/env bash
# =============================================================================
# scripts/slurm/run_baseline_slurm.sh
# Step 2b — Original MeshGraphNet (DeepMind mesh-edge) baseline, HPC (Slurm).
#
# Submits the 4 datasets as a SLURM array (one GPU per task, run in parallel).
# Each task runs its dataset's 3 seeds sequentially — no k dimension here,
# since 'mesh' connectivity is fixed (taken verbatim from the dataset's own
# `cells` via src/common.py::cells_to_edges), unlike the k-NN sweep.
#
# SLURM array mapping:
#   task 0–3   →  dataset_idx
#   datasets   : airfoil, cylinder_flow, flag_simple, deforming_plate  (4 datasets)
#   seeds      : 0, 1, 2   (run sequentially within each task)
#   total      : 4 tasks in parallel × 3 seeds sequential = 12 runs
#
# Properties:
#   Idempotent   — runs with existing history.json are skipped automatically.
#   Safe to kill — restart and it picks up from the last incomplete run/seed.
#   Per-run logs → logs/run_mesh_{dataset}_seed{s}.log
#   Per-task log → logs/baseline_slurm_<jobid>_<taskid>.log
#
# Usage:
#   sbatch scripts/slurm/run_baseline_slurm.sh
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/baseline_slurm_<jobid>_<taskid>.log
#
# Overrides:
#   TOTAL_STEPS=500000 sbatch scripts/slurm/run_baseline_slurm.sh
#
# Prerequisites:
#   - conda environment 'mgn_sensitivity' must be set up first:
#       sbatch scripts/slurm/setup_slurm.sh
#
# Tune the #SBATCH directives below to match your cluster before submitting.
# =============================================================================

#SBATCH --job-name=mgn_mesh_baseline
#SBATCH --array=0-3
#SBATCH --output=logs/baseline_slurm_%A_%a.log
#SBATCH --error=logs/baseline_slurm_%A_%a.log
#SBATCH --time=72:00:00
#SBATCH --partition=quad_rtx_8000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --mail-type=END,FAIL


set -euo pipefail

export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------
# Activate the conda environment
# ---------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-/home/cril/arafat/miniconda3}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME:-mgn_sensitivity}"

# Option B: module system (HPC clusters without conda)
# module load python/3.11 cuda/12.4 cudnn/9.0

ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${PYTHON:-${CONDA_BASE}/envs/${ENV_NAME}/bin/python}"

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
RESULTS_DIR="${PROJECT_ROOT}/results/connectivity"
LOG_DIR="${PROJECT_ROOT}/logs"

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

mkdir -p "${LOG_DIR}"

# ---------------------------------------------------------------------------
# Decode SLURM task ID → dataset  (one dataset per array task, in parallel)
# ---------------------------------------------------------------------------
DATASETS=("airfoil" "cylinder_flow" "flag_simple" "deforming_plate")
SEEDS=(0 1 2)

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
DATASET="${DATASETS[$TASK_ID]}"

TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
SAVE_EVERY="${SAVE_EVERY:-50000}"
DEVICE="${DEVICE:-cuda}"

TASK_LOG="${LOG_DIR}/baseline_slurm_${SLURM_JOB_ID:-local}_${TASK_ID}.log"
TOTAL_RUNS=${#SEEDS[@]}
COMPLETED=0
SKIPPED=0
FAILED=0

# ---------------------------------------------------------------------------
_log() { echo "$*" | tee -a "${TASK_LOG}"; }

_log "============================================================"
_log "  MeshGraphNet — Mesh-Edge Baseline (Slurm array task)"
_log "  node         : $(hostname)"
_log "  job id       : ${SLURM_JOB_ID:-local}"
_log "  array task   : ${TASK_ID} / 3"
_log "  dataset      : ${DATASET}"
_log "  connectivity : mesh (original DeepMind edges)"
_log "  seeds        : ${SEEDS[*]}"
_log "  total_steps  : ${TOTAL_STEPS}"
_log "  save_every   : ${SAVE_EVERY}"
_log "  device       : ${DEVICE}"
_log "  gpu          : ${CUDA_VISIBLE_DEVICES:-not set}"
_log "  task log     : ${TASK_LOG}"
_log "  started      : $(date)"
_log "============================================================"
_log ""

_log "  GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader 2>/dev/null || _log "  (nvidia-smi not available)"
_log ""

cd "${PROJECT_ROOT}"
TASK_START=$(date +%s)

for SEED in "${SEEDS[@]}"; do

    RUN_NAME="mesh_baseline_${DATASET}/seed${SEED}"
    DONE_FLAG="${RESULTS_DIR}/mesh_baseline_${DATASET}/seed${SEED}/history.json"
    RUN_LOG="${LOG_DIR}/run_mesh_${DATASET}_seed${SEED}.log"

    if [ -f "${DONE_FLAG}" ]; then
        _log "[SKIP ${COMPLETED}/${TOTAL_RUNS}] ${RUN_NAME} — already complete."
        SKIPPED=$(( SKIPPED + 1 ))
        COMPLETED=$(( COMPLETED + 1 ))
        continue
    fi

    _log ""
    _log "------------------------------------------------------------"
    _log "[RUN $((COMPLETED+1))/${TOTAL_RUNS}] ${RUN_NAME}"
    _log "  seed    : ${SEED}"
    _log "  time    : $(date)"
    _log "------------------------------------------------------------"

    RUN_START=$(date +%s)

    if "${PYTHON}" scripts/run_connectivity.py \
        --data_dir       data/ \
        --results_dir    "${RESULTS_DIR}" \
        --base_config    configs/base.yaml \
        --model_module   src.model \
        --dataset        "${DATASET}" \
        --connectivity   mesh \
        --seed           "${SEED}" \
        --total_steps    "${TOTAL_STEPS}" \
        --save_every     "${SAVE_EVERY}" \
        --device         "${DEVICE}" \
        2>&1 | tee "${RUN_LOG}" | tee -a "${TASK_LOG}"; then

        RUN_ELAPSED=$(( $(date +%s) - RUN_START ))
        RUN_MIN=$(( RUN_ELAPSED / 60 ))
        COMPLETED=$(( COMPLETED + 1 ))
        _log "  status  : PASSED  (${RUN_MIN} min)"

    else
        RUN_ELAPSED=$(( $(date +%s) - RUN_START ))
        RUN_MIN=$(( RUN_ELAPSED / 60 ))
        FAILED=$(( FAILED + 1 ))
        COMPLETED=$(( COMPLETED + 1 ))
        _log "  status  : FAILED  (${RUN_MIN} min) — continuing to next seed."
        _log "  log     : ${RUN_LOG}"
    fi

    _log "[Progress] ${COMPLETED}/${TOTAL_RUNS} done · ${FAILED} failed · ${SKIPPED} skipped."

done

TASK_ELAPSED=$(( $(date +%s) - TASK_START ))
TASK_MIN=$(( TASK_ELAPSED / 60 ))

_log ""
_log "============================================================"
_log "  Task ${TASK_ID} (${DATASET}) finished at $(date)"
_log "  total time   : ${TASK_MIN} min"
_log "  completed    : ${COMPLETED}/${TOTAL_RUNS}"
_log "  skipped      : ${SKIPPED}"
_log "  failed       : ${FAILED}"
_log "  results      : ${RESULTS_DIR}/mesh_baseline_${DATASET}/"
_log "============================================================"

if [ "${FAILED}" -gt 0 ]; then
    echo ""
    echo "WARNING: ${FAILED} seed(s) failed for ${DATASET}. Check ${TASK_LOG} for details."
    exit 1
fi
