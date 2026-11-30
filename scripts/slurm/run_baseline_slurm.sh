#!/usr/bin/env bash
# =============================================================================
# scripts/slurm/run_baseline_slurm.sh
# Step 2b — Original MeshGraphNet (DeepMind mesh-edge) baseline, HPC (Slurm).
#
# Submits the 12 (dataset, seed) runs as a SLURM array — ONE run per task,
# one GPU per task, all in parallel (subject to cluster scheduling). No k
# dimension here, since 'mesh' connectivity is fixed (taken verbatim from the
# dataset's own `cells` via src/common.py::cells_to_edges).
#
# One run per task (not 3 seeds sequentially per task) because a single
# 1M-step run takes ~17–24 h, so 3 sequential seeds (~52–70 h) exceed the
# 48 h at which job 12761884 was killed. With one run per task, each task
# finishes well inside --time even if the cluster caps jobs at 48 h.
#
# SLURM array mapping:
#   task_id    = dataset_idx * 3 + seed
#   datasets   : airfoil(0-2), cylinder_flow(3-5), flag_simple(6-8),
#                deforming_plate(9-11)
#   seeds      : 0, 1, 2
#   total      : 12 tasks = 12 runs
#
# Properties:
#   Idempotent   — a task whose history.json exists exits immediately.
#   Resumable    — an unfinished run resumes from its latest
#                  checkpoint_step*.pt (see src/train.py::_find_resume_checkpoint).
#   Per-run logs → logs/run_mesh_{dataset}_seed{s}.log   (overwritten each attempt)
#   Per-task log → logs/baseline_slurm_<arrayjobid>_<taskid>.log
#
# Usage:
#   sbatch scripts/slurm/run_baseline_slurm.sh                  # all 12 (finished ones skip)
#   sbatch --array=2,5,8,11 scripts/slurm/run_baseline_slurm.sh # only the seed-2 runs
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/baseline_slurm_<arrayjobid>_<taskid>.log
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
#SBATCH --array=0-11
#SBATCH --output=logs/baseline_slurm_%A_%a.log
#SBATCH --error=logs/baseline_slurm_%A_%a.log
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
# Activate the conda environment
# ---------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-${HOME}/miniconda3}"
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
# Decode SLURM task ID → (dataset, seed)
# ---------------------------------------------------------------------------
DATASETS=("airfoil" "cylinder_flow" "flag_simple" "deforming_plate")
SEEDS=(0 1 2)
N_SEEDS=${#SEEDS[@]}
N_TASKS=$(( ${#DATASETS[@]} * N_SEEDS ))

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
if [ "${TASK_ID}" -ge "${N_TASKS}" ]; then
    echo "ERROR: array task ${TASK_ID} out of range (0–$((N_TASKS-1)))" >&2
    exit 1
fi
DATASET="${DATASETS[$(( TASK_ID / N_SEEDS ))]}"
SEED="${SEEDS[$(( TASK_ID % N_SEEDS ))]}"

TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
SAVE_EVERY="${SAVE_EVERY:-50000}"
DEVICE="${DEVICE:-cuda}"

RUN_NAME="mesh_baseline_${DATASET}/seed${SEED}"
OUT_DIR="${RESULTS_DIR}/mesh_baseline_${DATASET}/seed${SEED}"
DONE_FLAG="${OUT_DIR}/history.json"
RUN_LOG="${LOG_DIR}/run_mesh_${DATASET}_seed${SEED}.log"

# ---------------------------------------------------------------------------
# stdout/stderr already go to the SLURM --output file (the per-task log), so
# _log only echoes — tee-ing into that same file again duplicated every line.
# ---------------------------------------------------------------------------
_log() { echo "$*"; }

_log "============================================================"
_log "  MeshGraphNet — Mesh-Edge Baseline (Slurm array task)"
_log "  node         : $(hostname)"
_log "  job id       : ${SLURM_ARRAY_JOB_ID:-local}_${TASK_ID} (${SLURM_JOB_ID:-local})"
_log "  array task   : ${TASK_ID} / $((N_TASKS-1))"
_log "  run          : ${RUN_NAME}"
_log "  connectivity : mesh (original DeepMind edges)"
_log "  total_steps  : ${TOTAL_STEPS}"
_log "  save_every   : ${SAVE_EVERY}"
_log "  device       : ${DEVICE}"
_log "  gpu          : ${CUDA_VISIBLE_DEVICES:-not set}"
_log "  run log      : ${RUN_LOG}"
_log "  started      : $(date)"
_log "============================================================"
_log ""

if [ -f "${DONE_FLAG}" ]; then
    _log "[SKIP] ${RUN_NAME} — already complete (${DONE_FLAG})."
    exit 0
fi

LATEST_CKPT=$(ls "${OUT_DIR}"/checkpoint_step*.pt 2>/dev/null | sort -V | tail -1 || true)
if [ -n "${LATEST_CKPT}" ]; then
    _log "  resume from  : $(basename "${LATEST_CKPT}")"
else
    _log "  resume from  : (none — starting from step 0)"
fi
_log ""

_log "  GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader 2>/dev/null || _log "  (nvidia-smi not available)"
_log ""

cd "${PROJECT_ROOT}"
RUN_START=$(date +%s)

# Overwrite the per-run log (as the full sweep does) — each attempt starts a
# fresh log; training state itself resumes from the latest checkpoint.
echo "################ attempt: job ${SLURM_ARRAY_JOB_ID:-local}_${TASK_ID} on $(hostname) at $(date) ################" \
    > "${RUN_LOG}"

STATUS=0
"${PYTHON}" scripts/run_connectivity.py \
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
    2>&1 | tee -a "${RUN_LOG}" || STATUS=$?

RUN_MIN=$(( ($(date +%s) - RUN_START) / 60 ))

_log ""
_log "============================================================"
if [ "${STATUS}" -eq 0 ] && [ -f "${DONE_FLAG}" ]; then
    _log "  ${RUN_NAME} PASSED  (${RUN_MIN} min)  at $(date)"
else
    _log "  ${RUN_NAME} FAILED  (exit ${STATUS}, ${RUN_MIN} min)  at $(date)"
    _log "  log     : ${RUN_LOG}"
fi
_log "  results : ${OUT_DIR}"
_log "============================================================"

[ "${STATUS}" -eq 0 ] && [ -f "${DONE_FLAG}" ]
