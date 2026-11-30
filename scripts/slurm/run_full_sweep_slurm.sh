#!/usr/bin/env bash
# =============================================================================
# scripts/slurm/run_full_sweep_slurm.sh
# Step 2a — Full connectivity sensitivity sweep on HPC cluster (Slurm).
#
# Runs all combinations sequentially on a single GPU node:
#   k values  : 3, 6, 9, 12, 16
#   datasets  : airfoil, cylinder_flow, flag_simple, deforming_plate
#   seeds     : 0, 1, 2
#   total     : 5 × 4 × 3 = 60 runs  (sequential on one node)
#
# Properties:
#   Idempotent   — runs with existing history.json are skipped automatically.
#   Safe to kill — restart and it picks up from the last incomplete run.
#   Per-run logs → logs/run_k{k}_{dataset}_seed{s}.log
#   Sweep log    → logs/sweep_<jobid>.log
#
# Usage:
#   sbatch scripts/slurm/run_full_sweep_slurm.sh
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/sweep_full_<jobid>.log
#
# Overrides:
#   TOTAL_STEPS=500000 sbatch scripts/slurm/run_full_sweep_slurm.sh
#
# For parallel execution (60 GPUs simultaneously), use instead:
#   sbatch scripts/slurm/run_slurm.sh
#
# Prerequisites:
#   - conda environment 'mgn_sensitivity' must be set up first:
#       sbatch scripts/slurm/setup_slurm.sh
#   - Pilot run passed:
#       sbatch scripts/slurm/pilot_slurm.sh
# =============================================================================

#SBATCH --job-name=mgn_full_sweep
#SBATCH --output=logs/sweep_full_%j.log
#SBATCH --error=logs/sweep_full_%j.log
#SBATCH --time=72:00:00
#SBATCH --partition=quad_rtx_8000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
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
# Sweep parameters — edit here to narrow scope
# ---------------------------------------------------------------------------
DATASETS=("airfoil" "cylinder_flow" "flag_simple" "deforming_plate")
K_VALUES=(3 6 9 12 16)
SEEDS=(0 1 2)

TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
SAVE_EVERY="${SAVE_EVERY:-50000}"
DEVICE="${DEVICE:-cuda}"

SWEEP_LOG="${LOG_DIR}/sweep_full_${SLURM_JOB_ID:-local}.log"
TOTAL_RUNS=$(( ${#DATASETS[@]} * ${#K_VALUES[@]} * ${#SEEDS[@]} ))
COMPLETED=0
SKIPPED=0
FAILED=0

# ---------------------------------------------------------------------------
_log() { echo "$*" | tee -a "${SWEEP_LOG}"; }

_log "============================================================"
_log "  MeshGraphNet — Full Connectivity Sweep (Slurm)"
_log "  node         : $(hostname)"
_log "  job id       : ${SLURM_JOB_ID:-local}"
_log "  project root : ${PROJECT_ROOT}"
_log "  conda env    : ${ENV_NAME}"
_log "  python       : ${PYTHON}"
_log "  datasets     : ${DATASETS[*]}"
_log "  k values     : ${K_VALUES[*]}"
_log "  seeds        : ${SEEDS[*]}"
_log "  total_steps  : ${TOTAL_STEPS}"
_log "  save_every   : ${SAVE_EVERY}"
_log "  total runs   : ${TOTAL_RUNS}"
_log "  device       : ${DEVICE}"
_log "  sweep log    : ${SWEEP_LOG}"
_log "  started      : $(date)"
_log "============================================================"
_log ""

# ---------------------------------------------------------------------------
# GPU info
# ---------------------------------------------------------------------------
_log "  GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader 2>/dev/null || _log "  (nvidia-smi not available)"
_log ""

cd "${PROJECT_ROOT}"
SWEEP_START=$(date +%s)

for DATASET in "${DATASETS[@]}"; do
    for K in "${K_VALUES[@]}"; do
        for SEED in "${SEEDS[@]}"; do

            RUN_NAME="knn_k${K}_${DATASET}/seed${SEED}"
            DONE_FLAG="${RESULTS_DIR}/knn_k${K}_${DATASET}/seed${SEED}/history.json"
            RUN_LOG="${LOG_DIR}/run_k${K}_${DATASET}_seed${SEED}.log"

            # ------------------------------------------------------------------
            # Skip completed runs
            # ------------------------------------------------------------------
            if [ -f "${DONE_FLAG}" ]; then
                _log "[SKIP ${COMPLETED}/${TOTAL_RUNS}] ${RUN_NAME} — already complete."
                SKIPPED=$(( SKIPPED + 1 ))
                COMPLETED=$(( COMPLETED + 1 ))
                continue
            fi

            _log ""
            _log "------------------------------------------------------------"
            _log "[RUN $((COMPLETED+1))/${TOTAL_RUNS}] ${RUN_NAME}"
            _log "  dataset : ${DATASET}"
            _log "  k       : ${K}"
            _log "  seed    : ${SEED}"
            _log "  time    : $(date)"
            _log "------------------------------------------------------------"

            RUN_START=$(date +%s)

            # ------------------------------------------------------------------
            # Run — catch failures without killing the whole sweep
            # ------------------------------------------------------------------
            if "${PYTHON}" scripts/run_connectivity.py \
                --data_dir       data/ \
                --results_dir    "${RESULTS_DIR}" \
                --base_config    configs/base.yaml \
                --model_module   src.model \
                --dataset        "${DATASET}" \
                --k              "${K}" \
                --seed           "${SEED}" \
                --total_steps    "${TOTAL_STEPS}" \
                --save_every     "${SAVE_EVERY}" \
                --device         "${DEVICE}" \
                2>&1 | tee "${RUN_LOG}" | tee -a "${SWEEP_LOG}"; then

                RUN_ELAPSED=$(( $(date +%s) - RUN_START ))
                RUN_MIN=$(( RUN_ELAPSED / 60 ))
                COMPLETED=$(( COMPLETED + 1 ))
                _log "  status  : PASSED  (${RUN_MIN} min)"

            else
                RUN_ELAPSED=$(( $(date +%s) - RUN_START ))
                RUN_MIN=$(( RUN_ELAPSED / 60 ))
                FAILED=$(( FAILED + 1 ))
                COMPLETED=$(( COMPLETED + 1 ))
                _log "  status  : FAILED  (${RUN_MIN} min) — continuing sweep."
                _log "  log     : ${RUN_LOG}"
            fi

            _log "[Progress] ${COMPLETED}/${TOTAL_RUNS} done · ${FAILED} failed · ${SKIPPED} skipped."

        done
    done
done

TOTAL_ELAPSED=$(( $(date +%s) - SWEEP_START ))
TOTAL_MIN=$(( TOTAL_ELAPSED / 60 ))

_log ""
_log "============================================================"
_log "  Sweep finished at $(date)"
_log "  total time   : ${TOTAL_MIN} min"
_log "  completed    : ${COMPLETED}/${TOTAL_RUNS}"
_log "  skipped      : ${SKIPPED}"
_log "  failed       : ${FAILED}"
_log "  results      : ${RESULTS_DIR}"
_log "  sweep log    : ${SWEEP_LOG}"
_log "============================================================"

if [ "${FAILED}" -gt 0 ]; then
    echo ""
    echo "WARNING: ${FAILED} run(s) failed. Check ${SWEEP_LOG} for details."
    exit 1
fi

echo ""
echo "Next step:"
echo "  sbatch scripts/slurm/collect_slurm.sh"