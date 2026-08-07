#!/usr/bin/env bash
# =============================================================================
# scripts/slurm/collect_slurm.sh
# Step 3 — Aggregate all run outputs into paper-ready tables (Slurm wrapper).
#
# Reads every results/connectivity/knn_k{k}_{dataset}/seed{s}/history.json
# and produces:
#   results/summary_table.csv   — one row per (dataset, k, seed)
#   results/aggregated.csv      — mean ± std per (dataset, k)
#   LaTeX tables printed to log — paste into your .tex file
#
# Usage:
#   sbatch scripts/slurm/collect_slurm.sh
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/collect_slurm_<jobid>.log
#
# Prerequisites:
#   - conda environment 'mgn_sensitivity' must be set up:
#       sbatch scripts/slurm/setup_slurm.sh
#   - At least one completed run in results/connectivity/:
#       sbatch scripts/slurm/run_slurm.sh
# =============================================================================

#SBATCH --job-name=mgn_collect
#SBATCH --output=logs/collect_slurm_%j.log
#SBATCH --error=logs/collect_slurm_%j.log
#SBATCH --time=00:30:00
#SBATCH --partition=core_C
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --mail-type=END,FAIL


set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CONDA_BASE="${CONDA_BASE:-/home/cril/arafat/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-mgn_sensitivity}"
PYTHON="${CONDA_BASE}/envs/${ENV_NAME}/bin/python"

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
RESULTS_DIR="${PROJECT_ROOT}/results/connectivity"
OUTPUT_DIR="${PROJECT_ROOT}/results"

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo "  MeshGraphNet — Collect & Report (Slurm)"
echo "  node        : $(hostname)"
echo "  job id      : ${SLURM_JOB_ID:-local}"
echo "  project root: ${PROJECT_ROOT}"
echo "  conda env   : ${ENV_NAME}"
echo "  python      : ${PYTHON}"
echo "  results_dir : ${RESULTS_DIR}"
echo "  output_dir  : ${OUTPUT_DIR}"
echo "  started     : $(date)"
echo "============================================================"
echo ""

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
if [ ! -f "${PYTHON}" ]; then
    echo "ERROR: Python not found at ${PYTHON}" >&2
    echo "       Run 'sbatch scripts/slurm/setup_slurm.sh' first." >&2
    exit 1
fi

if [ ! -d "${RESULTS_DIR}" ]; then
    echo "ERROR: results/connectivity/ not found at ${RESULTS_DIR}" >&2
    echo "       Run 'sbatch scripts/slurm/run_slurm.sh' first." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Count completed runs
# ---------------------------------------------------------------------------
N_DONE=$(find "${RESULTS_DIR}" -name "history.json" 2>/dev/null | wc -l | tr -d ' ')
echo "  Completed runs found: ${N_DONE} / 60"
echo ""

if [ "${N_DONE}" -eq 0 ]; then
    echo "  No runs completed yet. Run the sweep first:"
    echo "    sbatch scripts/slurm/run_slurm.sh"
    exit 0
fi

# ---------------------------------------------------------------------------
# Run collection script
# ---------------------------------------------------------------------------
cd "${PROJECT_ROOT}"

"${PYTHON}" scripts/collect_results.py \
    --results_dir "${RESULTS_DIR}" \
    --output_dir  "${OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# Check outputs
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
SUMMARY="${OUTPUT_DIR}/summary_table.csv"
AGGREGATED="${OUTPUT_DIR}/aggregated.csv"

if [ -f "${SUMMARY}" ] && [ -f "${AGGREGATED}" ]; then
    echo "  Collection PASSED at $(date)"
    echo ""
    echo "  Output files:"
    echo "    ${SUMMARY}"
    echo "    ${AGGREGATED}"
    echo ""
    echo "  Row counts:"
    echo "    summary_table.csv  : $(wc -l < "${SUMMARY}") lines"
    echo "    aggregated.csv     : $(wc -l < "${AGGREGATED}") lines"
    echo ""
    echo "  LaTeX tables printed above — copy into your .tex file"
else
    echo "  Collection FAILED at $(date)"
    echo "  Expected output files not found."
    echo "  Check log: logs/collect_slurm_${SLURM_JOB_ID:-*}.log"
    exit 1
fi
echo "============================================================"