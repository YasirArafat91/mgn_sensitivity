#!/usr/bin/env bash
# =============================================================================
# scripts/pilot_dp.sh
# Step 1 — Sanity-check run on the DeformingPlate dataset.
#
# Runs a single configuration:
#   dataset=deforming_plate | k=6 | seed=0 | 10,000 steps  (~5 min on GPU)
#
# DeformingPlate is a volumetric (tetrahedral) solid-mechanics mesh:
#   mesh_pos/world_pos are 3-D, node_type includes HANDLE(3)/OBSTACLE(1)
#   actuator nodes (excluded from the loss via the existing NORMAL|OUTFLOW
#   mask in src/train.py), and it uses the same Verlet/world_pos target
#   family as flag_simple (see src/dataset.py::DATASET_SPECS).
#
# On success, creates:
#   results/connectivity/knn_k6_deforming_plate/seed0/history.json
#   results/connectivity/knn_k6_deforming_plate/seed0/graph_stats.json
#   results/connectivity/knn_k6_deforming_plate/seed0/checkpoint_final.pt
#
# Usage:
#   ./scripts/pilot_dp.sh
#
# Overrides:
#   K=9 SEED=1 ./scripts/pilot_dp.sh
# =============================================================================

set -euo pipefail
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export PYTHONUNBUFFERED=1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BASE="${CONDA_BASE:-/home/cril/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${PYTHON:-${CONDA_BASE}/envs/${ENV_NAME}/bin/python}"

DATASET="deforming_plate"
K="${K:-6}"
SEED="${SEED:-0}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"
DEVICE="${DEVICE:-cuda}"
# Checkpoint every 2000 steps so a kill/close loses at most 2000 steps.
# (base.yaml default of 50000 >> 10000 pilot steps, so nothing would be saved.)
SAVE_EVERY="${SAVE_EVERY:-2000}"
# Limit trajectories loaded from TFRecord so pilot doesn't OOM.
# train.tfrecord is ~9.3 GB on disk (840 nodes x 400 frames x 4 dynamic
# floats/node); 20 trajectories (~100 MB decoded) is enough for a sanity check.
MAX_TRAJECTORIES="${MAX_TRAJECTORIES:-20}"

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/pilot_k${K}_${DATASET}_seed${SEED}.log"

echo "============================================================"
echo "  MeshGraphNet — Pilot Run (DeformingPlate)"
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
    echo "  Next: add deforming_plate to the full sweep / run_slurm.sh"
    echo "  dataset lists, then re-run:"
    echo "    ./scripts/run_full_sweep.sh"
else
    echo "  Pilot FAILED — ${RESULT} was not created."
    echo "  Check the log: ${LOG_FILE}"
    exit 1
fi
echo "============================================================"
