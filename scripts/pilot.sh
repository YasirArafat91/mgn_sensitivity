#!/usr/bin/env bash
# =============================================================================
# scripts/pilot.sh
# Step 1 — Sanity-check run.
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
#   ./scripts/pilot.sh
#
# Overrides:
#   DATASET=cylinder_flow K=9 SEED=1 ./scripts/pilot.sh
# =============================================================================

set -euo pipefail
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BASE="${CONDA_BASE:-/home/cril/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${PYTHON:-${CONDA_BASE}/envs/${ENV_NAME}/bin/python}"

DATASET="${DATASET:-airfoil}"
K="${K:-6}"
SEED="${SEED:-0}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
DEVICE="${DEVICE:-cuda}"
# Checkpoint every 2000 steps so a kill/close loses at most 2000 steps.
# (base.yaml default of 50000 >> 10000 pilot steps, so nothing would be saved.)
SAVE_EVERY="${SAVE_EVERY:-2000}"
# Limit trajectories loaded from TFRecord so pilot doesn't OOM.
# Airfoil train split is ~57 GB on disk; loading all of it would require
# tens of GB of RAM.  50 trajectories (~430 MB) is enough for a sanity check.
MAX_TRAJECTORIES="${MAX_TRAJECTORIES:-50}"

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/pilot_k${K}_${DATASET}_seed${SEED}.log"

echo "============================================================"
echo "  MeshGraphNet — Pilot Run"
echo "  dataset      : ${DATASET}"
echo "  k            : ${K}"
echo "  seed         : ${SEED}"
echo "  total_steps  : ${TOTAL_STEPS}"
echo "  save_every   : ${SAVE_EVERY}"
echo "  device       : ${DEVICE}"
echo "  max_trajs    : ${MAX_TRAJECTORIES}"
echo "  log file     : ${LOG_FILE}"
echo "============================================================"
echo ""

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
    --max_trajectories  "${MAX_TRAJECTORIES}" \
    2>&1 | tee "${LOG_FILE}"

RESULT="results/connectivity/knn_k${K}_${DATASET}/seed${SEED}/history.json"

echo ""
echo "============================================================"
if [ -f "${PROJECT_ROOT}/${RESULT}" ]; then
    echo "  Pilot PASSED — ${RESULT} exists."
    echo ""
    echo "  Next: run the full sweep."
    echo "    ./scripts/run_full_sweep.sh"
    echo "  Or on an HPC cluster:"
    echo "    sbatch scripts/run_slurm.sh"
else
    echo "  Pilot FAILED — ${RESULT} was not created."
    echo "  Check the log: ${LOG_FILE}"
    exit 1
fi
echo "============================================================"
