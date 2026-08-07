#!/usr/bin/env bash
# =============================================================================
# scripts/run_full_sweep.sh
# Step 2a — Full connectivity sensitivity sweep on a single machine.
#
# Runs all combinations:
#   k values  : 3, 6, 9, 12, 16
#   datasets  : airfoil, cylinder_flow, flag_simple, deforming_plate
#   seeds     : 0, 1, 2
#   total     : 5 × 4 × 3 = 60 runs  (sequential)
#
# Properties:
#   Idempotent   — runs with existing history.json are skipped automatically.
#   Safe to kill — restart and it picks up from the last incomplete run.
#   Per-run logs → logs/run_k{k}_{dataset}_seed{s}.log
#   Sweep log    → logs/sweep_{timestamp}.log
#
# Usage:
#   ./scripts/run_full_sweep.sh
#
# Overrides:
#   TOTAL_STEPS=500000 ./scripts/run_full_sweep.sh   # fewer steps
#   DEVICE=cpu         ./scripts/run_full_sweep.sh   # force CPU
# =============================================================================

set -euo pipefail

export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BASE="${CONDA_BASE:-/home/cril/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${PYTHON:-${CONDA_BASE}/envs/${ENV_NAME}/bin/python}"

# ---------------------------------------------------------------------------
# Sweep parameters — edit here to narrow scope
# ---------------------------------------------------------------------------
DATASETS=("airfoil" "cylinder_flow" "flag_simple" "deforming_plate")
K_VALUES=(3 6 9 12 16)
SEEDS=(0 1 2)

TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
DEVICE="${DEVICE:-cuda}"

RESULTS_DIR="${PROJECT_ROOT}/results/connectivity"
LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
SWEEP_LOG="${LOG_DIR}/sweep_${TIMESTAMP}.log"

TOTAL_RUNS=$(( ${#DATASETS[@]} * ${#K_VALUES[@]} * ${#SEEDS[@]} ))
COMPLETED=0
SKIPPED=0

# ---------------------------------------------------------------------------
_log() { echo "$*" | tee -a "${SWEEP_LOG}"; }

_log "============================================================"
_log "  MeshGraphNet — Full Connectivity Sweep"
_log "  started      : $(date)"
_log "  datasets     : ${DATASETS[*]}"
_log "  k values     : ${K_VALUES[*]}"
_log "  seeds        : ${SEEDS[*]}"
_log "  total_steps  : ${TOTAL_STEPS}"
_log "  total runs   : ${TOTAL_RUNS}"
_log "  device       : ${DEVICE}"
_log "  sweep log    : ${SWEEP_LOG}"
_log "============================================================"
_log ""

cd "${PROJECT_ROOT}"
SWEEP_START=$(date +%s)

for DATASET in "${DATASETS[@]}"; do
    for K in "${K_VALUES[@]}"; do
        for SEED in "${SEEDS[@]}"; do

            RUN_NAME="knn_k${K}_${DATASET}/seed${SEED}"
            DONE_FLAG="${RESULTS_DIR}/knn_k${K}_${DATASET}/seed${SEED}/history.json"
            RUN_LOG="${LOG_DIR}/run_k${K}_${DATASET}_seed${SEED}.log"

            # Skip completed runs
            if [ -f "${DONE_FLAG}" ]; then
                _log "[SKIP ${COMPLETED}/${TOTAL_RUNS}] ${RUN_NAME} — already complete."
                SKIPPED=$(( SKIPPED + 1 ))
                COMPLETED=$(( COMPLETED + 1 ))
                continue
            fi

            _log ""
            _log "------------------------------------------------------------"
            _log "[RUN $((COMPLETED+1))/${TOTAL_RUNS}] ${RUN_NAME}"
            _log "  time   : $(date)"
            _log "------------------------------------------------------------"

            RUN_START=$(date +%s)

            "${PYTHON}" scripts/run_connectivity.py \
                --data_dir       data/ \
                --results_dir    "${RESULTS_DIR}" \
                --base_config    configs/base.yaml \
                --model_module   src.model \
                --dataset        "${DATASET}" \
                --k              "${K}" \
                --seed           "${SEED}" \
                --total_steps    "${TOTAL_STEPS}" \
                --device         "${DEVICE}" \
                2>&1 | tee "${RUN_LOG}" | tee -a "${SWEEP_LOG}"

            RUN_ELAPSED=$(( $(date +%s) - RUN_START ))
            COMPLETED=$(( COMPLETED + 1 ))
            _log "  done   : $(date)  (${RUN_ELAPSED}s)"
            _log "[Progress] ${COMPLETED}/${TOTAL_RUNS} complete."

        done
    done
done

TOTAL_ELAPSED=$(( $(date +%s) - SWEEP_START ))
TOTAL_MIN=$(( TOTAL_ELAPSED / 60 ))

_log ""
_log "============================================================"
_log "  Sweep finished!"
_log "  total time   : ${TOTAL_MIN} min"
_log "  runs done    : ${COMPLETED}/${TOTAL_RUNS}  (${SKIPPED} skipped)"
_log "  results      : ${RESULTS_DIR}"
_log "============================================================"
echo ""
echo "Next step:"
echo "  ./scripts/collect_and_report.sh"
