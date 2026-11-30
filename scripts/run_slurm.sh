#!/usr/bin/env bash
# =============================================================================
# scripts/run_slurm.sh
# Step 2b — Parallel SLURM job array for HPC clusters.
#
# Submits all 60 runs as a SLURM array (one GPU per task).
# Reduces wall time from ~12 hrs (sequential) to ~1 hr (parallel).
#
# SLURM array mapping:
#   task 0–59  →  (k_idx, dataset_idx, seed)
#   k values   : 3, 6, 9, 12, 16                                  (5 values)
#   datasets   : airfoil, cylinder_flow, flag_simple, deforming_plate  (4 datasets)
#   seeds      : 0, 1, 2                                          (3 seeds)
#   formula    : task = seed + 3*(dataset_idx + 4*k_idx)
#
# Usage:
#   sbatch scripts/run_slurm.sh
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/slurm_<jobid>_<taskid>.log
#
# Tune the #SBATCH directives below to match your cluster before submitting.
# =============================================================================

#SBATCH --job-name=mgn_knn_sweep
#SBATCH --array=0-59
#SBATCH --output=logs/slurm_%A_%a.log
#SBATCH --error=logs/slurm_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=your.email@example.com

set -euo pipefail

export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1

# ---------------------------------------------------------------------------
# Activate the conda environment
# ---------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-${HOME}/miniconda3}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME:-mgn_sensitivity}"

# Option B: module system (HPC clusters without conda)
# module load python/3.11 cuda/12.4 cudnn/9.0

CONDA_BASE="${CONDA_BASE:-${HOME}/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${PYTHON:-${CONDA_BASE}/envs/${ENV_NAME}/bin/python}"

# ---------------------------------------------------------------------------
# Decode SLURM task ID → (k, dataset, seed)
# Layout: task = seed + N_SEEDS * (dataset_idx + N_DATASETS * k_idx)
# ---------------------------------------------------------------------------
K_VALUES=(3 6 9 12 16)
DATASETS=("airfoil" "cylinder_flow" "flag_simple" "deforming_plate")
SEEDS=(0 1 2)

N_K=${#K_VALUES[@]}           # 5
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

# ---------------------------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "============================================================"
echo "  SLURM Task  : ${TASK_ID} / 59"
echo "  dataset     : ${DATASET}"
echo "  k           : ${K}"
echo "  seed        : ${SEED}"
echo "  node        : $(hostname)"
echo "  gpu         : ${CUDA_VISIBLE_DEVICES:-not set}"
echo "  total_steps : ${TOTAL_STEPS}"
echo "  started     : $(date)"
echo "============================================================"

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
    --device         cuda

echo ""
echo "Task ${TASK_ID} finished at $(date)."
