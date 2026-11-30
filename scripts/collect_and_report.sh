#!/usr/bin/env bash
# =============================================================================
# scripts/collect_and_report.sh
# Step 3 — Aggregate all run outputs into paper-ready tables.
#
# Reads every results/connectivity/knn_k{k}_{dataset}/seed{s}/history.json
# and produces:
#   results/summary_table.csv   — one row per (dataset, k, seed)
#   results/aggregated.csv      — mean ± std per (dataset, k)
#   LaTeX tables printed to console — paste into your .tex file
#
# Usage:
#   ./scripts/collect_and_report.sh
# =============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

RESULTS_DIR="${PROJECT_ROOT}/results/connectivity"
OUTPUT_DIR="${PROJECT_ROOT}/results"

echo "============================================================"
echo "  MeshGraphNet — Collect & Report"
echo "  results_dir : ${RESULTS_DIR}"
echo "  output_dir  : ${OUTPUT_DIR}"
echo "============================================================"
echo ""

cd "${PROJECT_ROOT}"

# Count completed runs
# 60 = knn sweep (5 k-values x 4 datasets x 3 seeds), 12 = mesh baseline (4 datasets x 3 seeds)
N_DONE=$(find "${RESULTS_DIR}" -name "history.json" 2>/dev/null | wc -l | tr -d ' ')
echo "  Completed runs found: ${N_DONE} / 72  (60 knn sweep + 12 mesh baseline)"
echo ""

if [ "${N_DONE}" -eq 0 ]; then
    echo "  No runs completed yet. Run the pilot first:"
    echo "    ./scripts/pilot.sh"
    exit 0
fi

# Airfoil was retrained (v2: velocity-scaled noise, corrected rollout metric);
# its runs supersede the v1 Airfoil runs in results/connectivity.
OVERRIDE_ARGS=()
[ -d "${PROJECT_ROOT}/results/airfoil_v2" ] && OVERRIDE_ARGS=(--override_dir "${PROJECT_ROOT}/results/airfoil_v2")

"${PYTHON}" scripts/collect_results.py \
    --results_dir "${RESULTS_DIR}" \
    "${OVERRIDE_ARGS[@]}" \
    --output_dir  "${OUTPUT_DIR}"

echo ""
echo "============================================================"
echo "  Output files:"
echo "    results/summary_table.csv  — raw per-seed results"
echo "    results/aggregated.csv     — mean ± std (for paper tables)"
echo "  LaTeX tables printed above  — copy into your .tex file"
echo "============================================================"
