# Sensitivity of MeshGraphNet to Graph Connectivity in Engineering Simulation
## LoG 2026 Conference

Research question: does increasing k-NN connectivity (k = 3, 6, 9, 12, 16) monotonically
improve accuracy, or is there a sweet spot — and does the answer differ between
steady-state CFD (Airfoil), transient fluid flow (CylinderFlow), and cloth dynamics
(FlagSimple)?

---
run_full_sweep_slurm.sh Sequential on 1 GPU~72 hrs GPUs are scarce
run_slurm.sh 60 parallel GPUs~1 hr GPUs are available  Full sweep (parallel)

## Environment

| Component | Version |
|-----------|---------|
| Python | 3.11.15 |
| PyTorch | 2.12.1+cu130 |
| CUDA | 13.0 |
| TensorFlow (CPU) | 2.21.0 (TFRecord I/O only) |
| SciPy | 1.17.1 |
| NumPy | 2.4.6 |
| PyYAML | 6.0.3 |
| Conda env | `mgn_sensitivity` |

Tested on: NVIDIA GeForce RTX 3060 (12.5 GB VRAM), driver 595.71.05.

> **Note:** Triton is intentionally **not** installed. The training loop runs in
> PyTorch eager mode (`TORCHDYNAMO_DISABLE=1`). Triton 3.7.1 crashes at import
> time when `tensorflow-cpu` is already loaded in the same process.

---

## Project structure

```
mgn_sensitivity/
│
├── configs/
│   └── base.yaml                    # shared hyperparameters (lr, steps, eval)
│
├── src/
│   ├── graph_builder.py             # k-NN / mesh connectivity + edge features
│   ├── dataset.py                   # TFRecord loader → PyTorch tensors
│   ├── model.py                     # EncodeProcessDecode + OnlineNormalizer
│   ├── train.py                     # training loop, masked loss, checkpointing
│   └── evaluate.py                  # rollout evaluation, CostTracker
│
├── scripts/
│   ├── setup.sh                     # [STEP 0] create conda env, install deps
│   ├── test_smoke.py                # [VERIFY] 22 unit tests, no data required
│   ├── pilot.sh                     # [STEP 1] single run: airfoil k=6 seed=0
│   ├── run_full_sweep.sh            # [STEP 2a] 60 runs, sequential
│   ├── run_slurm.sh                 # [STEP 2b] 60 runs, SLURM job array
│   ├── collect_and_report.sh        # [STEP 3] aggregate → CSV + LaTeX
│   ├── run_connectivity.py          # Python runner (called by .sh scripts)
│   └── collect_results.py           # Python aggregator (called by .sh scripts)
│
├── meshgraphnets/                   # DeepMind reference code (TF1 + Sonnet)
│   ├── core_model.py                # EncodeProcessDecode reference
│   ├── cfd_model.py                 # airfoil / cylinder_flow reference
│   ├── cloth_model.py               # flag_simple reference
│   ├── normalization.py             # Normalizer reference
│   └── common.py                    # NodeType enum, triangles_to_edges
│
├── data/
│   ├── airfoil/        meta.json  train.tfrecord  valid.tfrecord  test.tfrecord
│   ├── cylinder_flow/  meta.json  ...
│   └── flag_simple/    meta.json  ...
│
├── results/
│   └── connectivity/
│       └── knn_k{k}_{dataset}/seed{s}/
│           ├── history.json          # train loss + val RMSE per step
│           ├── graph_stats.json      # num_edges, density, avg_degree
│           ├── checkpoint_best.pt
│           ├── checkpoint_step{N}.pt # periodic checkpoints (kill-safe)
│           └── checkpoint_final.pt
│
└── logs/                            # per-run .log files + sweep summary
```

---

## Quickstart

### Step 0 — Setup (once)

```bash
chmod +x scripts/*.sh
./scripts/setup.sh
conda activate mgn_sensitivity
```

The script creates a fresh `mgn_sensitivity` conda env, installs PyTorch
2.4.1+cu121 (or the versions in `setup.sh`), `tensorflow-cpu`, and all
dependencies, then explicitly removes Triton and runs a self-test.

### Step 0.5 — Smoke test (no data required)

```bash
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
python scripts/test_smoke.py
```

Runs 22 synthetic tests covering MLP depth, OnlineNormalizer, graph builder,
forward shapes for all three datasets, backward pass, Trainer (20-step loop +
checkpoint resume), and rollout evaluation. Should print `22 passed`.

### Step 1 — Pilot (~10–15 min on RTX 3060)

```bash
./scripts/pilot.sh
```

Runs airfoil / k=6 / seed=0 for 10 000 steps with 50 training trajectories.
On success, creates `results/connectivity/knn_k6_airfoil/seed0/history.json`.

Override options:
```bash
DATASET=cylinder_flow K=9 SEED=1 ./scripts/pilot.sh
TOTAL_STEPS=5000 MAX_TRAJECTORIES=10 ./scripts/pilot.sh   # faster debug run
```

### Step 2a — Full sweep, single machine (~8 hrs on A100)

```bash
./scripts/run_full_sweep.sh
```

Runs 5 k-values × 4 datasets × 3 seeds = **60 runs** sequentially.
Idempotent — completed runs (with `history.json`) are skipped automatically.
Safe to kill and restart.

```bash
TOTAL_STEPS=500000 ./scripts/run_full_sweep.sh   # fewer steps
DEVICE=cpu ./scripts/run_full_sweep.sh            # force CPU
```

### Step 2b — Full sweep, HPC cluster (~1 hr parallel)

```bash
sbatch scripts/run_slurm.sh
```

Submits 60 SLURM array tasks, one GPU per task.
Edit `--partition`, `--gres`, `--time`, and `--mail-user` at the top of
`scripts/run_slurm.sh` before submitting.

### Step 3 — Collect results

```bash
./scripts/collect_and_report.sh
```

Produces:
- `results/summary_table.csv` — raw per-seed metrics
- `results/aggregated.csv` — mean ± std across seeds
- LaTeX table printed to console

---

## Model architecture

The PyTorch model in `src/model.py` is a faithful port of
`meshgraphnets/core_model.py` (EncodeProcessDecode) with dataset-specific
input/output sizes from `cfd_model.py` and `cloth_model.py`.

### Input features

| Dataset | Node features | Size | Edge features | Size |
|---------|--------------|------|---------------|------|
| airfoil | velocity(t) + node_type_onehot | 2+9=**11** | rel\_mesh\_pos + dist | **3** |
| cylinder\_flow | velocity(t) + node\_type\_onehot | 2+9=**11** | rel\_mesh\_pos + dist | **3** |
| flag\_simple | (world\_pos[t]−world\_pos[t−1]) + node\_type\_onehot | 3+9=**12** | rel\_mesh\_pos + dist | **3** |

Node type is one-hot encoded with `NodeType.SIZE = 9` (matches `common.py`).

### Targets (delta prediction)

| Dataset | Target | Formula |
|---------|--------|---------|
| airfoil / cylinder\_flow | velocity change | `vel[t+1] − vel[t]` |
| flag\_simple | acceleration (Verlet) | `pos[t+1] − 2·pos[t] + pos[t−1]` |

The model predicts **deltas**, not absolute values. The output normalizer
normalizes the target before computing the loss and is inverted at inference
to recover physical units.

### Loss function

```
loss = mean_{free nodes} ( sum_dims (network_output − normalize(target_delta))² )
```

Loss mask: only `NORMAL (0)` and `OUTFLOW (5)` nodes contribute gradients.
Boundary, obstacle, and inflow nodes are excluded (matches `cfd_model.py:82–85`).

### Rollout integration

```
# CFD:
new_velocity = cur_velocity + output_normalizer.inverse(network_output)

# Cloth (Verlet):
new_world_pos = 2·cur_pos − prev_pos + output_normalizer.inverse(network_output)
```

### Hyperparameters (base.yaml)

| Parameter | Value |
|-----------|-------|
| Message passing steps | 15 |
| Latent size | 128 |
| MLP layers per block | 2 |
| Learning rate | 1e-4 |
| LR decay | ×0.1 over 5M steps |
| Total steps | 1 000 000 |
| Eval every | 10 000 steps |
| AMP (GPU only) | fp16 |

---

## Connectivity variants

| k | Edges per node | Notes |
|---|---------------|-------|
| 3 | 3.0 | Very sparse |
| 6 | 6.0 | Typical mesh density — baseline |
| 9 | 9.0 | Wider receptive field |
| 12 | 12.0 | Dense — may over-smooth |
| 16 | 16.0 | Very dense — likely over-smooths |

k-NN graphs are built from `mesh_pos` (static) using `scipy.spatial.KDTree`
(O(N log N)). Edge features are `sender_pos − receiver_pos` displacement
plus Euclidean norm, matching the DeepMind sign convention.

---

## Checkpoint resume

Training is kill-safe. Periodic checkpoints are written every `save_every`
steps (default 50 000; pilot uses 2 000). On restart, the latest
`checkpoint_step{N}.pt` is automatically detected and training resumes from
step N+1 with the same model, optimizer, scheduler, and history.

---

## Single-run command

```bash
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
python scripts/run_connectivity.py \
    --dataset cylinder_flow --k 9 --seed 1 \
    --data_dir data/ --results_dir results/connectivity \
    --base_config configs/base.yaml --model_module src.model \
    --total_steps 1000000 --device cuda
```
# mgn_sensitivity
