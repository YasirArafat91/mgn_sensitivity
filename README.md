# How Much Connectivity Does MeshGraphNet Need? Revisiting k-NN Graph Construction

Code, configurations and aggregated results for the IDA 2027 paper
*"How Much Connectivity Does MeshGraphNet Need? Revisiting k-NN Graph Construction"*
(Springer LNCS).

MeshGraphNets (MGN) pass messages along the edges of a simulation mesh. When no
suitable mesh is available, practitioners often substitute k-nearest-neighbor
(k-NN) graphs built from node positions. This repository measures the effect of
that choice. It compares k-NN connectivity for **k ∈ {3, 6, 9, 12, 16}** with the
**native mesh** on four public MeshGraphNets benchmarks: compressible flow
(Airfoil), incompressible flow (CylinderFlow), solid mechanics (DeformingPlate)
and cloth (FlagSimple). The comparison covers rollout error, peak GPU memory and
training step time. In total there are **72 training runs**
(4 datasets × 6 connectivity conditions × 3 seeds).

### Key findings

- Error drops from k = 3 to k = 6 on every dataset. Very sparse graphs should be avoided.
- On Airfoil (the largest mesh), error keeps falling up to k = 16: 21% below the
  mesh baseline, at 2.4× its memory.
- On the three smaller meshes, k > 6 does not improve consistently. Seed variance
  is about twice the connectivity effect.
- At matched average degree, k-NN and mesh graphs show no detectable difference (p ≥ 0.55).
- Recommendation: when no mesh is available, choose k close to the native mesh
  degree (k ≈ 6–9). Increase k on large meshes only when the accuracy gain
  justifies the memory cost.

---

## Results at a glance

Mean relative ℓ2 rollout error (50 steps) ± std over 3 seeds, from
[`results/aggregated.csv`](results/aggregated.csv):

| Dataset | k = 3 | k = 6 | k = 9 | k = 12 | k = 16 | mesh |
|---|---|---|---|---|---|---|
| Airfoil | 0.0801 ± 0.0029 | 0.0216 ± 0.0010 | 0.0186 ± 0.0003 | 0.0178 ± 0.0010 | **0.0172 ± 0.0002** | 0.0218 ± 0.0010 |
| CylinderFlow | 0.2114 ± 0.0157 | 0.1926 ± 0.0156 | 0.2118 ± 0.0028 | 0.2280 ± 0.0262 | 0.2209 ± 0.0196 | **0.1895 ± 0.0247** |
| DeformingPlate | 0.2727 ± 0.0453 | 0.2507 ± 0.1386 | 0.3186 ± 0.0276 | 0.4905 ± 0.2285 | 0.2475 ± 0.0687 | **0.2336 ± 0.1412** |
| FlagSimple | 0.4661 ± 0.1265 | 0.3544 ± 0.0338 | 0.3415 ± 0.0280 | 0.3393 ± 0.0140 | **0.3385 ± 0.0305** | 0.3904 ± 0.0522 |

Paired t-tests (consecutive k and k vs. mesh) are in
[`figures/significance_report.txt`](figures/significance_report.txt).

| Rel. ℓ2 vs. k | Memory / step time vs. k | Accuracy vs. cost |
|---|---|---|
| ![](figures/fig_rell2_vs_k.png) | ![](figures/fig_compute_vs_k.png) | ![](figures/fig_pareto.png) |

---

## Repository structure

```
mgn_sensitivity/
├── src/                         # PyTorch MeshGraphNet implementation
│   ├── common.py                #   NodeType enum, cells → mesh edges
│   ├── graph_builder.py         #   k-NN (KDTree) / native-mesh connectivity + edge features
│   ├── dataset.py               #   TFRecord loader, per-dataset specs (noise, features)
│   ├── model.py                 #   EncodeProcessDecode + online normalizer
│   ├── train.py                 #   training loop, masked loss, resumable checkpoints
│   └── evaluate.py              #   ground-truth rollout evaluation, cost tracking
│
├── configs/
│   ├── base.yaml                # shared hyperparameters (all runs)
│   └── generate_configs.py
│
├── scripts/
│   ├── setup.sh                 # create the conda env
│   ├── test_smoke.py            # unit/smoke tests, no data required
│   ├── pilot.sh, pilot_dp.sh    # single short pilot runs
│   ├── run_connectivity.py      # single-run entry point (called by all drivers)
│   ├── run_full_sweep.sh        # k-NN sweep, local, sequential
│   ├── run_baseline_sweep.sh    # native-mesh baseline, local, sequential
│   ├── run_airfoil_retrain.sh   # Airfoil v2 runs (+ test-split eval), local GPUs
│   ├── evaluate_checkpoint.py   # score a checkpoint on any split → eval_{split}_{ckpt}.json
│   ├── collect_results.py       # runs → summary_table.csv / aggregated.csv / LaTeX
│   ├── collect_and_report.sh    # wrapper around collect_results.py
│   ├── ablation_analysis.py     # post-hoc ablations reported in the paper
│   └── slurm/                   # SLURM equivalents of the drivers above
│
├── plot/
│   ├── make_sensitivity_plots.py   # matplotlib figures + significance report
│   └── make_tikz_figures.py        # pgfplots/TikZ versions used in the paper
│
├── figures/                     # generated figures (PDF/PNG, TikZ), significance report
│   └── v1_only/                 #   superseded figures with the v1 Airfoil runs
│
└── results/
    ├── summary_table.csv        # one row per (dataset, connectivity, k, seed): 72 rows
    ├── aggregated.csv           # mean ± std over seeds (paper tables)
    ├── airfoil_v2_test.csv      # Airfoil v2 runs scored on the held-out test split
    ├── connectivity/            # per-run JSON for the sweep + mesh baseline
    ├── airfoil_v2/              # per-run JSON for the Airfoil v2 runs
    └── v1_only/                 # superseded tables with the v1 Airfoil runs
```

Each run folder `results/<root>/{knn_k{k},mesh_baseline}_{dataset}/seed{s}/` contains:

- `history.json`: training loss and validation metrics.
- `graph_stats.json`: number of edges, average degree and density.
- Airfoil v2 only: `eval_test_{best,final}.json`.

Model checkpoints (~50 GB) and training logs are not included.

> **Airfoil v1 vs. v2.** The first Airfoil runs used CylinderFlow's training noise
> (σ = 0.02), which is negligible at Airfoil's velocity scale. They were also
> validated with a flawed rollout metric. Airfoil was therefore retrained ("v2")
> with σ = 10 and the ground-truth rollout metric. The paper and the top-level
> CSVs/figures use v2: `collect_results.py --override_dir results/airfoil_v2`
> replaces the v1 Airfoil rows. The v1 outputs are kept in `*/v1_only/` for
> transparency.

---

## Setup

Tested with Python 3.11, PyTorch 2.12 (CUDA 13.0), TensorFlow-CPU 2.21 (TFRecord
I/O only), SciPy 1.17, NumPy 2.4. The paper's runs used one NVIDIA Quadro RTX
8000 (48 GB) per run.

```bash
chmod +x scripts/*.sh scripts/slurm/*.sh
./scripts/setup.sh                 # creates the 'mgn_sensitivity' conda env
conda activate mgn_sensitivity     # (or: pip install -r requirements.txt)
```

The scripts look for conda in `${HOME}/miniconda3`. Set `CONDA_BASE=/path/to/conda`
if yours is elsewhere. Before submitting the SLURM scripts, edit their
`#SBATCH --partition`, `--mail-user` and `--time` lines.

> Triton is intentionally not installed and training runs in PyTorch eager mode
> (`TORCHDYNAMO_DISABLE=1`). Triton crashes at import when `tensorflow-cpu` is
> loaded in the same process.

### Data

Download the four datasets with DeepMind's
[`download_dataset.sh`](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets)
into `data/`:

```
data/{airfoil,cylinder_flow,deforming_plate,flag_simple}/  meta.json  train.tfrecord  valid.tfrecord  test.tfrecord
```

### Smoke test (no data needed)

```bash
export TORCHDYNAMO_DISABLE=1 TORCH_COMPILE_DISABLE=1
python scripts/test_smoke.py
```

---

## Reproducing the paper

Every driver is **idempotent**: finished runs (with `history.json`) are skipped.
Every driver is also **resumable**: an interrupted run restarts from its latest
`checkpoint_step*.pt`. One 10⁶-step run takes 15–36 h, about 1,300 GPU-hours in total.

| Step | Local | SLURM |
|---|---|---|
| Pilot | `./scripts/pilot.sh` | `sbatch scripts/slurm/pilot_slurm.sh` |
| k-NN sweep (60 runs) | `./scripts/run_full_sweep.sh` | `sbatch scripts/slurm/run_slurm.sh` (array) |
| Mesh baseline (12 runs) | `./scripts/run_baseline_sweep.sh` | `sbatch scripts/slurm/run_baseline_slurm.sh` |
| Airfoil v2 (18 runs + test eval) | `GPUS=0,1 ./scripts/run_airfoil_retrain.sh` | `sbatch scripts/slurm/run_airfoil_retrain_slurm.sh` |
| Aggregate | `./scripts/collect_and_report.sh` | `sbatch scripts/slurm/collect_results_slrum.sh` |

Single run:

```bash
python scripts/run_connectivity.py \
    --dataset cylinder_flow --connectivity knn --k 9 --seed 1 \
    --data_dir data/ --results_dir results/connectivity \
    --base_config configs/base.yaml --model_module src.model \
    --total_steps 1000000 --device cuda
# native mesh baseline: --connectivity mesh (no --k)
```

### Regenerate tables, figures and ablations from the shipped results (no GPU)

```bash
python scripts/collect_results.py --results_dir results/connectivity \
       --override_dir results/airfoil_v2 --output_dir results
python plot/make_sensitivity_plots.py results/summary_table.csv -o figures/
python plot/make_tikz_figures.py      results/summary_table.csv -o figures/tikz
python scripts/ablation_analysis.py
```

`collect_results.py` reads `history.json`/`graph_stats.json`, which are shipped.
The plotting and ablation scripts only need the CSVs and the shipped `history.json` files.

---

## Model and training

A PyTorch port of DeepMind's MeshGraphNets (EncodeProcessDecode). The architecture
and hyperparameters are identical across all connectivity conditions. Only the
graph changes.

| Model & loss | | Optimization & evaluation | |
|---|---|---|---|
| Message passing | 15 steps | Optimizer | Adam, lr 1e-4, exp. decay |
| Latent size | 128 | Training | 10⁶ steps, batch 1 |
| MLPs | 2 hidden layers, LayerNorm | Grad clip / precision | 1.0 / fp16 AMP |
| Normalization | online mean/std | Rollout | 50 steps; RMSE, rel. ℓ2 |
| Parameters | ≈ 2.33 M | Validation | every 10⁴ steps |
| Loss | MSE on free nodes (NORMAL, OUTFLOW) | Seeds | 0, 1, 2 |

- **Connectivity.** k-NN graphs are built on `mesh_pos` with `scipy.spatial.KDTree`.
  They have k directed edges per node, with self-loops excluded. The mesh
  baseline uses the dataset's own `cells` (triangles/tetrahedra → deduplicated
  two-way edges). Edge features are the relative `mesh_pos` displacement and its
  norm: D = 3 for the 2-D meshes, D = 4 for DeformingPlate.
- **Targets.** For CFD datasets the model predicts the velocity change
  `v[t+1] − v[t]`. For cloth and solid datasets it predicts the acceleration
  `x[t+1] − 2x[t] + x[t−1]` (Verlet). Predictions are de-normalized and
  integrated during rollout.
- **Training noise.** Gaussian noise is added to the inputs of normal nodes, as
  in MGN. The per-dataset σ and γ are in `src/dataset.py::DATASET_SPECS`.

---

## Citation

```bibtex
@inproceedings{mgn_sensitivity_ida2027,
  title     = {How Much Connectivity Does MeshGraphNet Need? Revisiting $k$-NN Graph Construction},
  booktitle = {Advances in Intelligent Data Analysis (IDA 2027)},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2027}
}
```

## Acknowledgements

Built on [MeshGraphNets](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets)
(Pfaff et al., ICLR 2021) and its public datasets.
