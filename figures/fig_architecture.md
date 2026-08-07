# MeshGraphNet — Encode · Process · Decode

Model architecture used across every run of the k-NN connectivity sensitivity study
(`src/model.py`). The architecture is held fixed at `k ∈ {3, 6, 9, 12, 16}` — only the
graph construction upstream (`src/graph_builder.py`) changes, which is what makes this a
controlled study of connectivity rather than a study of model capacity.

**≈2.33M parameters** · **latent size L = 128** · **×15 processor steps** · **2 MLP hidden
layers** · **1 edge set (k-NN)**

---

## System pipeline

The independent variable of the study — connectivity `k` — enters at the second stage.
Everything from *MeshGraphNet* onward is identical regardless of which `k` produced the
edges.

```mermaid
flowchart LR
    A["MeshDataset\nTFRecord → tensors"] --> B["GraphBuilder\nk-NN, k∈{3,6,9,12,16}"]
    B --> C["MeshGraphNet\nEncode·Process·Decode"]
    C --> D["Normalizer⁻¹\n→ physical Δ"]
    D --> E["Integration\nCFD / Verlet"]
    E --> F["Loss / Rollout RMSE"]
```

---

## Inside MeshGraphNet

Node and edge features are online-normalized, embedded to latent size `L=128`, passed
through 15 rounds of message passing, then decoded back to a per-node delta. `F`, `D`
and `O` vary by dataset — see the table below.

```mermaid
flowchart LR
    IN["Node / edge tensors\n[N,F] · [E,D]"] --> NORM["Online Normalizer\n(x−μ)/σ\nrunning mean/std"]
    NORM --> ENC_N["Node MLP\nF → 128"]
    NORM --> ENC_E["Edge MLP\nD → 128"]
    ENC_N --> PROC
    ENC_E --> PROC
    PROC["GraphNetBlock\nv,e → v′,e′\n×15, independent weights/step"] -. loops ×15 .-> PROC
    PROC --> DEC["Decoder MLP\n128 → O\nno LayerNorm"]
    DEC --> OUT["Δ (normalized)\n[N,O]"]

    style ENC_N fill:#e8c98a,stroke:#a8701f
    style ENC_E fill:#e8c98a,stroke:#a8701f
    style PROC fill:#e8c98a,stroke:#a8701f
    style DEC fill:#e8c98a,stroke:#a8701f
    style NORM stroke-dasharray: 4 3
```

Legend: **filled/amber** = learned MLP · **dashed** = fixed op, no parameters · plain box
= data tensor.

---

## Inside one GraphNetBlock

Runs 15 times with independent weights per step (residual at every step, so depth cannot
degrade signal). Every node aggregates messages from its k-NN neighbors each step — the
receptive field grows by one hop per step, ×15 total.

```mermaid
flowchart TD
    S1["1 · edge update, per edge set\ne′ = EdgeMLP( concat[ v[src], v[dst], e ] ) + e"]
    S2["2 · aggregate\nagg = scatter_add( e′, index=dst )   // per receiver node"]
    S3["3 · node update\nv′ = NodeMLP( concat[ v, agg ] ) + v"]
    S1 --> S2 --> S3
```

---

## Downstream: physical integration

Outside the model, `src/evaluate.py::evaluate_rollout` denormalizes the predicted delta
and integrates it — the formula depends on target type, not on connectivity.

| Branch | Datasets | Formula |
|---|---|---|
| Velocity update | airfoil · cylinder_flow — steady / transient CFD | `v[t+1] = v[t] + Δv` |
| Verlet update | flag_simple · deforming_plate — cloth / solid mechanics | `x[t+1] = 2·x[t] − x[t−1] + Δa` |

Loss is masked to `NORMAL(0)` and `OUTFLOW(5)` nodes only (`src/train.py::_compute_loss`).

---

## Per-dataset I/O sizes

Node input = dynamic field + 9-D node-type one-hot. Edge input = relative position +
Euclidean norm.

| Dataset | F (node in) | D (edge in) | O (output) | Target |
|---|---|---|---|---|
| airfoil | 11 | 3 | 2 | velocity change |
| cylinder_flow | 11 | 3 | 2 | velocity change |
| flag_simple | 12 | 3 | 3 | acceleration (Verlet) |
| deforming_plate | 12 | 4 | 3 | acceleration (Verlet) |

---

## Hyperparameters

`configs/base.yaml` — identical across every k and dataset in the sweep.

| Parameter | Value |
|---|---|
| Message passing steps | 15 |
| Latent size | 128 |
| MLP hidden layers | 2 |
| Learning rate | 1e-4 |
| LR decay | ×0.1 / 5,000,000 steps |
| Total steps (full run) | 1,000,000 |
| Gradient clip | 1.0 |
| Batch size | 1 graph / step |
| Precision | fp16 AMP (CUDA) |
| Rollout steps (eval) | 50 |

---

## Notes

**Training noise** (`src/dataset.py::_apply_noise`, train split only) — CFD family:
`scale=0.02, γ=1.0` on velocity · cloth/solid family: `scale=0.003, γ=0.1` on world_pos.
Zeroed at non-NORMAL nodes; ports DeepMind's `split_and_preprocess`.

Architecture is a faithful PyTorch port of DeepMind's `meshgraphnets/core_model.py`
(`EncodeProcessDecode`), with dataset-specific I/O from `cfd_model.py` / `cloth_model.py`.
