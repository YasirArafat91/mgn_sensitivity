#!/usr/bin/env bash
# =============================================================================
# scripts/slurm/run_airfoil_retrain_slurm.sh
# Airfoil retraining + validation (v2), HPC (Slurm).
#
# Why a retrain: the v1 airfoil runs (results/connectivity/*_airfoil) were
# trained with cylinder_flow's velocity noise (0.02), which is ~1% of
# airfoil's per-step |Δv| (~2 m/s on O(100) m/s flow) — effectively no noise —
# and validated with a rollout metric that scored every step against frame
# t+1 (a do-nothing model scored best). v2 uses:
#   - airfoil noise_scale = 10.0           (src/dataset.py::DATASET_SPECS)
#   - ground-truth rollout validation      (src/evaluate.py — step k vs t+k,
#     boundary nodes held at ground truth, start frames spread over all
#     validation trajectories)
#
# Each array task = one (connectivity, seed) run, then validation:
#   1. train 1M steps (resumes from the latest checkpoint_step*.pt)
#   2. score checkpoint_best.pt and checkpoint_final.pt on the held-out
#      TEST split → eval_test_{best,final}.json  (scripts/evaluate_checkpoint.py)
#
# SLURM array mapping:
#   task_id     = config_idx * 3 + seed
#   configs     : mesh(0-2), k3(3-5), k6(6-8), k9(9-11), k12(12-14), k16(15-17)
#   seeds       : 0, 1, 2
#   total       : 18 tasks, ~23 h each (airfoil ≈ 0.075 s/step)
#
# Properties:
#   Idempotent   — training is skipped when history.json exists, and each
#                  test evaluation is skipped when its eval_test_*.json exists.
#   Resumable    — an unfinished run resumes from its latest checkpoint.
#   Results      → results/airfoil_v2/{mesh_baseline,knn_k{k}}_airfoil/seed{s}/
#                  (separate from v1 so old runs are not mistaken for done)
#   Per-run logs → logs/run_airfoil_v2_{exp}_seed{s}.log   (overwritten each attempt)
#   Per-task log → logs/airfoil_v2_slurm_<arrayjobid>_<taskid>.log
#
# Usage:
#   PILOT=1 sbatch --array=0 scripts/slurm/run_airfoil_retrain_slurm.sh   # ~15 min smoke test
#   sbatch scripts/slurm/run_airfoil_retrain_slurm.sh                     # all 18 runs
#   sbatch --array=0-2 scripts/slurm/run_airfoil_retrain_slurm.sh         # mesh baseline only
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/airfoil_v2_slurm_<arrayjobid>_<taskid>.log
#
# Overrides:
#   TOTAL_STEPS=500000 NOISE_SCALE=5 sbatch scripts/slurm/run_airfoil_retrain_slurm.sh
#   (a non-default NOISE_SCALE should also get its own RESULTS_DIR)
# =============================================================================

#SBATCH --job-name=mgn_airfoil_v2
#SBATCH --array=0-17
#SBATCH --output=logs/airfoil_v2_slurm_%A_%a.log
#SBATCH --error=logs/airfoil_v2_slurm_%A_%a.log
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
export TF_CPP_MIN_LOG_LEVEL=2

# ---------------------------------------------------------------------------
# Activate the conda environment
# ---------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-${HOME}/miniconda3}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME:-mgn_sensitivity}"

ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${PYTHON:-${CONDA_BASE}/envs/${ENV_NAME}/bin/python}"

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOG_DIR="${PROJECT_ROOT}/logs"

# ---------------------------------------------------------------------------
# Run parameters  (PILOT=1 → short smoke test in a separate results dir)
# ---------------------------------------------------------------------------
DATASET="airfoil"
CONFIGS=("mesh" 3 6 9 12 16)
SEEDS=(0 1 2)

if [ "${PILOT:-0}" = "1" ]; then
    TOTAL_STEPS="${TOTAL_STEPS:-2000}"
    SAVE_EVERY="${SAVE_EVERY:-1000}"
    MAX_TRAJ="${MAX_TRAJ:-10}"
    EVAL_SAMPLES="${EVAL_SAMPLES:-10}"
    RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/results/airfoil_v2_pilot}"
else
    TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
    SAVE_EVERY="${SAVE_EVERY:-50000}"
    MAX_TRAJ="${MAX_TRAJ:-}"
    EVAL_SAMPLES="${EVAL_SAMPLES:-100}"
    RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/results/airfoil_v2}"
fi
NOISE_SCALE="${NOISE_SCALE:-}"     # empty → src/dataset.py default (10.0)
DEVICE="${DEVICE:-cuda}"

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
if [ ! -f "${PYTHON}" ]; then
    echo "ERROR: Python not found at ${PYTHON}" >&2
    echo "       Run 'sbatch scripts/slurm/setup_slurm.sh' first." >&2
    exit 1
fi

if [ ! -d "${PROJECT_ROOT}/data/${DATASET}" ]; then
    echo "ERROR: data/${DATASET} not found under ${PROJECT_ROOT}" >&2
    exit 1
fi

mkdir -p "${LOG_DIR}" "${RESULTS_DIR}"

# ---------------------------------------------------------------------------
# Decode SLURM task ID → (connectivity, seed)
# ---------------------------------------------------------------------------
N_SEEDS=${#SEEDS[@]}
N_TASKS=$(( ${#CONFIGS[@]} * N_SEEDS ))

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
if [ "${TASK_ID}" -ge "${N_TASKS}" ]; then
    echo "ERROR: array task ${TASK_ID} out of range (0–$((N_TASKS-1)))" >&2
    exit 1
fi
CONFIG="${CONFIGS[$(( TASK_ID / N_SEEDS ))]}"
SEED="${SEEDS[$(( TASK_ID % N_SEEDS ))]}"

if [ "${CONFIG}" = "mesh" ]; then
    EXP="mesh_baseline"
    CONN_ARGS=(--connectivity mesh)
else
    EXP="knn_k${CONFIG}"
    CONN_ARGS=(--connectivity knn --k "${CONFIG}")
fi

RUN_NAME="${EXP}_${DATASET}/seed${SEED}"
OUT_DIR="${RESULTS_DIR}/${EXP}_${DATASET}/seed${SEED}"
DONE_FLAG="${OUT_DIR}/history.json"
RUN_LOG="${LOG_DIR}/run_airfoil_v2_${EXP}_seed${SEED}.log"

EXTRA_ARGS=()
[ -n "${MAX_TRAJ}" ]    && EXTRA_ARGS+=(--max_trajectories "${MAX_TRAJ}")
[ -n "${NOISE_SCALE}" ] && EXTRA_ARGS+=(--noise_scale "${NOISE_SCALE}")

# stdout/stderr already go to the SLURM --output file (the per-task log).
_log() { echo "$*"; }

_log "============================================================"
_log "  MeshGraphNet — Airfoil retrain + validation (v2)"
_log "  node         : $(hostname)"
_log "  job id       : ${SLURM_ARRAY_JOB_ID:-local}_${TASK_ID} (${SLURM_JOB_ID:-local})"
_log "  array task   : ${TASK_ID} / $((N_TASKS-1))"
_log "  run          : ${RUN_NAME}"
_log "  pilot        : ${PILOT:-0}"
_log "  total_steps  : ${TOTAL_STEPS}"
_log "  save_every   : ${SAVE_EVERY}"
_log "  noise_scale  : ${NOISE_SCALE:-default (src/dataset.py)}"
_log "  test samples : ${EVAL_SAMPLES}"
_log "  results      : ${OUT_DIR}"
_log "  run log      : ${RUN_LOG}"
_log "  started      : $(date)"
_log "============================================================"
_log ""

_log "  GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader 2>/dev/null || _log "  (nvidia-smi not available)"
_log ""

cd "${PROJECT_ROOT}"
TASK_START=$(date +%s)
STATUS=0

# ---------------------------------------------------------------------------
# 1. Train
# ---------------------------------------------------------------------------
if [ -f "${DONE_FLAG}" ]; then
    _log "[1/2 TRAIN] SKIP — already complete (${DONE_FLAG})."
else
    LATEST_CKPT=$(ls "${OUT_DIR}"/checkpoint_step*.pt 2>/dev/null | sort -V | tail -1 || true)
    _log "[1/2 TRAIN] resume from: ${LATEST_CKPT:+$(basename "${LATEST_CKPT}")}${LATEST_CKPT:-(none — step 0)}"

    echo "################ attempt: job ${SLURM_ARRAY_JOB_ID:-local}_${TASK_ID} on $(hostname) at $(date) ################" \
        > "${RUN_LOG}"

    "${PYTHON}" scripts/run_connectivity.py \
        --data_dir       data/ \
        --results_dir    "${RESULTS_DIR}" \
        --base_config    configs/base.yaml \
        --model_module   src.model \
        --dataset        "${DATASET}" \
        "${CONN_ARGS[@]}" \
        --seed           "${SEED}" \
        --total_steps    "${TOTAL_STEPS}" \
        --save_every     "${SAVE_EVERY}" \
        --device         "${DEVICE}" \
        "${EXTRA_ARGS[@]}" \
        2>&1 | tee -a "${RUN_LOG}" || STATUS=$?

    if [ "${STATUS}" -ne 0 ] || [ ! -f "${DONE_FLAG}" ]; then
        _log ""
        _log "  ${RUN_NAME} TRAINING FAILED (exit ${STATUS}) — see ${RUN_LOG}"
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# 2. Validate on the held-out test split
# ---------------------------------------------------------------------------
for CKPT in best final; do
    EVAL_JSON="${OUT_DIR}/eval_test_${CKPT}.json"
    if [ -f "${EVAL_JSON}" ]; then
        _log "[2/2 TEST ] ${CKPT}: SKIP — ${EVAL_JSON} exists."
        continue
    fi
    if [ ! -f "${OUT_DIR}/checkpoint_${CKPT}.pt" ]; then
        # checkpoint_best.pt is only written at validation (every eval_every
        # = 10k steps), so short pilots have none — not an error.
        _log "[2/2 TEST ] ${CKPT}: SKIP — checkpoint_${CKPT}.pt not found."
        continue
    fi
    _log "[2/2 TEST ] ${CKPT}: evaluating checkpoint_${CKPT}.pt on test split"
    "${PYTHON}" scripts/evaluate_checkpoint.py \
        --run_dir       "${OUT_DIR}" \
        --dataset       "${DATASET}" \
        "${CONN_ARGS[@]}" \
        --split         test \
        --checkpoint    "${CKPT}" \
        --max_samples   "${EVAL_SAMPLES}" \
        --data_dir      data/ \
        --base_config   configs/base.yaml \
        --model_module  src.model \
        --device        "${DEVICE}" \
        ${MAX_TRAJ:+--max_trajectories "${MAX_TRAJ}"} \
        2>&1 | tee -a "${RUN_LOG}" || STATUS=$?
    if [ "${STATUS}" -ne 0 ] || [ ! -f "${EVAL_JSON}" ]; then
        _log "  ${RUN_NAME} TEST EVAL (${CKPT}) FAILED (exit ${STATUS}) — see ${RUN_LOG}"
        exit 1
    fi
done

TASK_MIN=$(( ($(date +%s) - TASK_START) / 60 ))
_log ""
_log "============================================================"
_log "  ${RUN_NAME} PASSED  (${TASK_MIN} min)  at $(date)"
_log "  history : ${DONE_FLAG}"
_log "  test    : ${OUT_DIR}/eval_test_{best,final}.json"
_log "============================================================"
