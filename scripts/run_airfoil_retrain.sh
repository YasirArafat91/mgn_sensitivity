#!/usr/bin/env bash
# =============================================================================
# scripts/run_airfoil_retrain.sh
# Airfoil retrain + test validation (v2) on local GPU(s) — no SLURM needed.
#
# Runs the same 18 runs as scripts/slurm/run_airfoil_retrain_slurm.sh
#   configs : mesh, k3, k6, k9, k12, k16   ×   seeds : 0, 1, 2
# and, for each run, reuses that script's exact train → test-eval logic
# (it runs fine outside SLURM), so local and cluster results are identical.
#
# Runs are spread round-robin over the GPUs in $GPUS; each GPU works through
# its queue one run at a time (~23 h per run on a Quadro RTX 8000). Order is
# mesh baseline first, then k = 3 … 16, so the baseline finishes earliest.
#
#   1 GPU  : 18 runs sequential  ≈ 17 days
#   4 GPUs : 4–5 runs per GPU    ≈ 4–5 days
#
# Properties (inherited from the SLURM script):
#   Idempotent  — finished runs (history.json + eval_test_*.json) are skipped.
#   Resumable   — Ctrl-C / logout / crash is safe; re-run the same command and
#                 each unfinished run resumes from its latest checkpoint.
#
# Usage (from mgn_sensitivity/, on the GPU machine; use tmux/screen or nohup
# because this runs for days):
#   PILOT=1 GPUS=0 ./scripts/run_airfoil_retrain.sh          # ~15 min smoke test
#   GPUS=0,1,2,3 ./scripts/run_airfoil_retrain.sh            # full retrain
#   GPUS=0 TASKS="0 1 2" ./scripts/run_airfoil_retrain.sh    # mesh baseline only
#   nohup env GPUS=0,1 ./scripts/run_airfoil_retrain.sh > logs/airfoil_v2_local.out 2>&1 &
#
# Task ids (same as the SLURM array):
#   mesh 0-2 · k3 3-5 · k6 6-8 · k9 9-11 · k12 12-14 · k16 15-17   (id = cfg*3 + seed)
#
# Other overrides passed through: TOTAL_STEPS, SAVE_EVERY, NOISE_SCALE,
#   RESULTS_DIR, EVAL_SAMPLES, MAX_TRAJ, CONDA_BASE, CONDA_ENV_NAME, PYTHON
# Monitor:
#   tail -f logs/airfoil_v2_local_task<id>.log        # one run
#   grep -h "PASSED\|FAILED" logs/airfoil_v2_local_task*.log
# =============================================================================

set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ONE="${PROJECT_ROOT}/scripts/slurm/run_airfoil_retrain_slurm.sh"
LOG_DIR="${PROJECT_ROOT}/logs"

GPUS="${GPUS:-0}"
if [ -z "${TASKS:-}" ]; then
    # pilot: a single run (mesh seed 0) unless TASKS is given; else all 18
    if [ "${PILOT:-0}" = "1" ]; then TASKS="0"; else TASKS="$(seq -s ' ' 0 17)"; fi
fi

IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
read -r -a TASK_LIST <<< "${TASKS}"

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
fail() { echo "ERROR: $*" >&2; exit 1; }

[ -f "${RUN_ONE}" ]                        || fail "missing ${RUN_ONE}"
[ -d "${PROJECT_ROOT}/data/airfoil" ]      || fail "data/airfoil not found under ${PROJECT_ROOT}"
[ -f "${PROJECT_ROOT}/data/airfoil/test.tfrecord" ] || fail "data/airfoil/test.tfrecord not found"
command -v nvidia-smi >/dev/null           || fail "nvidia-smi not found — run this on a GPU machine"

N_GPU_VISIBLE=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
for g in "${GPU_LIST[@]}"; do
    [[ "${g}" =~ ^[0-9]+$ ]] && [ "${g}" -lt "${N_GPU_VISIBLE}" ] \
        || fail "GPU '${g}' not available (this machine has ${N_GPU_VISIBLE}: $(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' '))"
done
for t in "${TASK_LIST[@]}"; do
    [[ "${t}" =~ ^[0-9]+$ ]] && [ "${t}" -le 17 ] || fail "task id '${t}' out of range 0–17"
done

mkdir -p "${LOG_DIR}"
cd "${PROJECT_ROOT}"

echo "============================================================"
echo "  Airfoil retrain + test validation (v2) — local GPUs"
echo "  host        : $(hostname)"
echo "  gpus        : ${GPU_LIST[*]}"
echo "  tasks       : ${TASK_LIST[*]}  (${#TASK_LIST[@]} runs)"
echo "  pilot       : ${PILOT:-0}"
echo "  results     : ${RESULTS_DIR:-results/airfoil_v2$([ "${PILOT:-0}" = 1 ] && echo _pilot)}"
echo "  task logs   : ${LOG_DIR}/airfoil_v2_local_task<id>.log"
echo "  started     : $(date)"
echo "============================================================"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader \
    | sed 's/^/  gpu /'
echo ""

# ---------------------------------------------------------------------------
# One worker per GPU: runs its share of the tasks sequentially.
# ---------------------------------------------------------------------------
STATUS_DIR=$(mktemp -d "${LOG_DIR}/.airfoil_v2_status.XXXX")

worker() {
    local gpu="$1" slot="$2" n_gpu="$3" i task log
    for i in "${!TASK_LIST[@]}"; do
        [ $(( i % n_gpu )) -eq "${slot}" ] || continue
        task="${TASK_LIST[$i]}"
        log="${LOG_DIR}/airfoil_v2_local_task${task}.log"
        echo "[$(date '+%F %T')] gpu ${gpu}: start task ${task}  → ${log}"
        if CUDA_VISIBLE_DEVICES="${gpu}" SLURM_ARRAY_TASK_ID="${task}" \
           SLURM_SUBMIT_DIR="${PROJECT_ROOT}" DEVICE=cuda \
           bash "${RUN_ONE}" > "${log}" 2>&1; then
            echo "[$(date '+%F %T')] gpu ${gpu}: task ${task} PASSED"
            echo "${task} PASSED" >> "${STATUS_DIR}/gpu${gpu}"
        else
            echo "[$(date '+%F %T')] gpu ${gpu}: task ${task} FAILED — see ${log}"
            echo "${task} FAILED" >> "${STATUS_DIR}/gpu${gpu}"
        fi
    done
}

PIDS=()
cleanup() {
    echo ""
    echo "Interrupted — stopping workers (re-run the same command to resume)."
    for p in "${PIDS[@]}"; do pkill -TERM -P "${p}" 2>/dev/null; kill -TERM "${p}" 2>/dev/null; done
    exit 130
}
trap cleanup INT TERM

for slot in "${!GPU_LIST[@]}"; do
    worker "${GPU_LIST[$slot]}" "${slot}" "${#GPU_LIST[@]}" &
    PIDS+=($!)
done
wait "${PIDS[@]}"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
N_PASS=$(cat "${STATUS_DIR}"/gpu* 2>/dev/null | grep -c PASSED)
FAILED_TASKS=$(cat "${STATUS_DIR}"/gpu* 2>/dev/null | awk '/FAILED/{print $1}' | sort -n | tr '\n' ' ')
rm -rf "${STATUS_DIR}"

echo ""
echo "============================================================"
echo "  finished    : $(date)"
echo "  passed      : ${N_PASS} / ${#TASK_LIST[@]}"
echo "  failed      : ${FAILED_TASKS:-none}"
echo "============================================================"
if [ -n "${FAILED_TASKS}" ]; then
    echo "Re-run failed tasks (they resume from their last checkpoint):"
    echo "  GPUS=${GPUS} TASKS=\"${FAILED_TASKS% }\" $0"
    exit 1
fi
echo "Check that every run actually learned (loss should fall well below ~2 by 30k steps):"
echo "  grep -h 'step  *30000 ' logs/run_airfoil_v2_*_seed*.log"
