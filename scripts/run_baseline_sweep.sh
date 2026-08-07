#!/usr/bin/env bash
# =============================================================================
# scripts/run_baseline_sweep.sh
# Step 2b — Original MeshGraphNet (DeepMind mesh-edge) baseline sweep.
#
# Runs the 'mesh' GraphBuilder baseline — connectivity taken verbatim from
# each dataset's own `cells` via src/common.py::cells_to_edges (triangles_to_edges
# / tetrahedra_to_edges), i.e. no k-NN substitution. This is the reference
# point the k-NN sweep (run_full_sweep.sh) is measured against.
#
# Runs all combinations:
#   connectivity : mesh (fixed — no k dimension)
#   datasets     : airfoil, cylinder_flow, flag_simple, deforming_plate
#   seeds        : 0, 1, 2
#   total        : 4 × 3 = 12 runs  (sequential)
#
# Properties:
#   Idempotent   — runs with existing history.json are skipped automatically.
#   Safe to kill — restart and it picks up from the last incomplete run.
#   Per-run logs → logs/run_mesh_{dataset}_seed{s}.log
#   Sweep log    → logs/baseline_sweep_{timestamp}.log
#
# Usage:
#   ./scripts/run_baseline_sweep.sh
#
# Overrides:
#   TOTAL_STEPS=500000 ./scripts/run_baseline_sweep.sh   # fewer steps
#   DEVICE=cpu         ./scripts/run_baseline_sweep.sh   # force CPU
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
SEEDS=(0 1 2)

TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
DEVICE="${DEVICE:-cuda}"

RESULTS_DIR="${PROJECT_ROOT}/results/connectivity"
LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
SWEEP_LOG="${LOG_DIR}/baseline_sweep_${TIMESTAMP}.log"

TOTAL_RUNS=$(( ${#DATASETS[@]} * ${#SEEDS[@]} ))
COMPLETED=0
SKIPPED=0

# ---------------------------------------------------------------------------
_log() { echo "$*" | tee -a "${SWEEP_LOG}"; }

_log "============================================================"
_log "  MeshGraphNet — Mesh-Edge Baseline Sweep"
_log "  started      : $(date)"
_log "  datasets     : ${DATASETS[*]}"
_log "  connectivity : mesh (original DeepMind edges)"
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
    for SEED in "${SEEDS[@]}"; do

        RUN_NAME="mesh_baseline_${DATASET}/seed${SEED}"
        DONE_FLAG="${RESULTS_DIR}/mesh_baseline_${DATASET}/seed${SEED}/history.json"
        RUN_LOG="${LOG_DIR}/run_mesh_${DATASET}_seed${SEED}.log"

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
            --connectivity   mesh \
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

TOTAL_ELAPSED=$(( $(date +%s) - SWEEP_START ))
TOTAL_MIN=$(( TOTAL_ELAPSED / 60 ))

_log ""
_log "============================================================"
_log "  Baseline sweep finished!"
_log "  total time   : ${TOTAL_MIN} min"
_log "  runs done    : ${COMPLETED}/${TOTAL_RUNS}  (${SKIPPED} skipped)"
_log "  results      : ${RESULTS_DIR}"
_log "============================================================"
echo ""
echo "Next step:"
echo "  ./scripts/collect_and_report.sh   (note: parses knn_k{k}_{dataset} names —"
echo "  see mesh_baseline_{dataset} runs above for extending it to the baseline)"
