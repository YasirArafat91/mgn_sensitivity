"""
scripts/run_connectivity.py
---------------------------
Python experiment runner for the k-NN connectivity sensitivity study.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

# We run in pure eager mode — no torch.compile, no dynamo.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch

# Defense-in-depth: if triton is installed, import it NOW before TensorFlow
# loads its C++ libraries.  PyTorch 2.12 wraps Adam.__init__ with @torch.compile
# which lazily imports torch._dynamo; _dynamo.utils then probes for triton at
# module-level.  If TF's native libs are already resident at that point, triton's
# own init crashes with SIGSEGV.  Pre-caching triton in sys.modules makes the
# later probe a no-op.  If triton is absent (our preferred state), this is a
# harmless no-op.
try:
    import triton as _triton_preload  # noqa: F401
except Exception:
    pass
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph_builder import GraphBuilder, graph_stats
from src.dataset       import MeshDataset, mesh_collate
from src.train         import Trainer
from torch.utils.data  import DataLoader


DATASETS = ["airfoil", "cylinder_flow", "flag_simple", "deforming_plate"]
K_VALUES = [3, 6, 9, 12, 16]
SEEDS    = [0, 1, 2]

DATASET_OUTPUT_SIZES = {
    "airfoil":         2,
    "cylinder_flow":   2,
    "flag_simple":     3,
    "deforming_plate": 3,
}

# Node input = dynamic velocity/world_pos + 9-D node-type one-hot
# CFD:             velocity(2) + one_hot(9) = 11
# cloth:            velocity(3) + one_hot(9) = 12  (velocity = world_pos[t]-world_pos[t-1])
# deforming_plate:  velocity(3) + one_hot(9) = 12  (same Lagrangian construction as cloth)
DATASET_NODE_INPUT_SIZES = {
    "airfoil":         11,
    "cylinder_flow":   11,
    "flag_simple":     12,
    "deforming_plate": 12,
}
# Edge input = relative mesh_pos displacement + Euclidean norm
# airfoil/cylinder_flow: mesh_pos is 2-D → [dx, dy, dist] = 3
# flag_simple:           mesh_pos is 2-D UV → [dx, dy, dist] = 3
#   (world_pos edge component omitted for k-NN study; connectivity is static)
# deforming_plate:       mesh_pos is 3-D (volumetric tet mesh) → [dx, dy, dz, dist] = 4
DATASET_EDGE_INPUT_SIZES = {
    "airfoil":         3,
    "cylinder_flow":   3,
    "flag_simple":     3,
    "deforming_plate": 4,
}


def parse_args():
    p = argparse.ArgumentParser(
        description="MeshGraphNet k-NN connectivity sensitivity experiment"
    )
    p.add_argument("--data_dir",     default="data")
    p.add_argument("--results_dir",  default="results/connectivity")
    p.add_argument("--base_config",  default="configs/base.yaml")
    p.add_argument("--model_module", default="src.model")
    p.add_argument("--total_steps",      type=int, default=None)
    p.add_argument("--save_every",       type=int, default=None,
                   help="Override base.yaml save_every (e.g. 2000 for pilot runs)")
    p.add_argument("--device",           default="auto")
    p.add_argument("--max_trajectories", type=int, default=None,
                   help="Cap trajectories loaded per split (pilot use)")
    p.add_argument("--dataset",     default=None, choices=DATASETS)
    p.add_argument("--k",           type=int, default=None, choices=K_VALUES)
    p.add_argument("--seed",        type=int, default=None)
    p.add_argument("--connectivity", default="knn", choices=["knn", "mesh"],
                   help="'knn' sweeps --k (default); 'mesh' runs the original "
                        "DeepMind mesh-edge baseline (src/common.py::cells_to_edges) "
                        "— --k is ignored in that mode.")
    p.add_argument("--noise_scale", type=float, default=None,
                   help="Override the dataset's training-noise std "
                        "(src/dataset.py::DATASET_SPECS noise_scale)")
    return p.parse_args()


def load_model(
    module_path:     str,
    cfg:             dict,
    output_size:     int,
    node_input_size: int = 3,
    edge_input_size: int = 3,
) -> torch.nn.Module:
    """Dynamically imports MeshGraphNet from module_path."""
    mod        = importlib.import_module(module_path)
    ModelClass = getattr(mod, "MeshGraphNet")
    mc         = cfg.get("model", {})
    return ModelClass(
        message_passing_steps = mc.get("message_passing_steps", 15),
        latent_size           = mc.get("latent_size",           128),
        num_mlp_layers        = mc.get("num_mlp_layers",        2),
        output_size           = output_size,
        node_input_size       = node_input_size,
        edge_input_size       = edge_input_size,
        use_normalizer        = mc.get("use_normalizer",        True),
        max_accumulations     = mc.get("max_accumulations",     10 ** 6),
        std_epsilon           = mc.get("std_epsilon",           1e-8),
    )


def run_single(
    dataset_name:         str,
    k:                    int | None,
    seed:                 int,
    cfg:                  dict,
    data_dir:             str,
    results_dir:          str,
    model_module:         str,
    device:               torch.device,
    connectivity:         str = "knn",
    total_steps_override: int | None = None,
    save_every_override:  int | None = None,
    max_trajectories:     int | None = None,
    noise_scale:          float | None = None,
):
    exp_name  = "mesh_baseline" if connectivity == "mesh" else f"knn_k{k}"
    run_label = f"{exp_name}_{dataset_name}/seed{seed}"
    out_dir   = os.path.join(results_dir, f"{exp_name}_{dataset_name}", f"seed{seed}")
    done_flag = os.path.join(out_dir, "history.json")

    if os.path.exists(done_flag):
        print(f"[Skip] {run_label} — already complete.")
        return

    print(f"\n{'='*60}")
    print(f"[Run]  {run_label}")
    if connectivity == "mesh":
        print(f"  dataset : {dataset_name}  |  connectivity : mesh (baseline)  |  seed : {seed}")
    else:
        print(f"  dataset : {dataset_name}  |  k : {k}  |  seed : {seed}")
    print(f"{'='*60}")

    if total_steps_override or save_every_override:
        cfg = dict(cfg)
        overrides: dict = {}
        if total_steps_override:
            overrides["total_steps"] = total_steps_override
        if save_every_override:
            overrides["save_every"] = save_every_override
        cfg["training"] = {**cfg.get("training", {}), **overrides}

    # Force CUDA initialisation before TensorFlow spawns its C++ reader
    # threads.  Without this, libcuda is loaded mid-flight by a TF thread
    # while PyTorch's CUDA context is still uninitialized, causing SIGSEGV.
    if device.type == "cuda":
        torch.zeros(1, device=device)

    builder = (
        GraphBuilder({"type": "mesh"})
        if connectivity == "mesh"
        else GraphBuilder({"type": "knn", "k": k})
    )

    ds_dir   = os.path.join(data_dir, dataset_name)
    val_max  = max(10, max_trajectories // 10) if max_trajectories else None
    train_ds = MeshDataset(ds_dir, dataset_name, split="train",
                           graph_builder=builder, fraction=1.0, seed=seed,
                           max_trajectories=max_trajectories,
                           noise_scale=noise_scale)
    print(f"  train noise : scale={train_ds.spec['noise_scale']}  gamma={train_ds.spec['noise_gamma']}")
    val_ds   = MeshDataset(ds_dir, dataset_name, split="valid",
                           graph_builder=builder, fraction=1.0, seed=seed,
                           max_trajectories=val_max)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              collate_fn=mesh_collate, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                              collate_fn=mesh_collate, num_workers=0)

    sample0 = train_ds[0]
    stats   = graph_stats(sample0["pos"], sample0["edge_index"])
    print(f"  graph stats : {stats}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "graph_stats.json"), "w") as f:
        json.dump({"k": k, "dataset": dataset_name, **stats}, f, indent=2)

    output_size = DATASET_OUTPUT_SIZES[dataset_name]
    model       = load_model(
        model_module, cfg, output_size,
        node_input_size = DATASET_NODE_INPUT_SIZES[dataset_name],
        edge_input_size = DATASET_EDGE_INPUT_SIZES[dataset_name],
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params:,}")

    trainer       = Trainer(cfg, model, train_loader, val_loader, device, out_dir, seed=seed,
                            save_every=save_every_override)
    final_metrics = trainer.run()

    print(f"[Done] {run_label}  RMSE={final_metrics['mean_rmse']:.4e}")


def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[Setup] Device : {device}")

    with open(args.base_config) as f:
        cfg = yaml.safe_load(f)

    datasets = [args.dataset] if args.dataset else DATASETS
    seeds    = [args.seed]    if args.seed is not None else SEEDS
    # 'mesh' has no k dimension — it's DeepMind's fixed original connectivity.
    k_values = [None] if args.connectivity == "mesh" else ([args.k] if args.k else K_VALUES)

    total = len(datasets) * len(k_values) * len(seeds)
    print(f"[Setup] Planned runs : {total}")
    print(f"  datasets     : {datasets}")
    print(f"  connectivity : {args.connectivity}")
    if args.connectivity == "knn":
        print(f"  k values     : {k_values}")
    print(f"  seeds        : {seeds}\n")

    done = 0
    for ds in datasets:
        for k in k_values:
            for s in seeds:
                run_single(
                    dataset_name=ds, k=k, seed=s,
                    cfg=cfg,
                    data_dir=args.data_dir,
                    results_dir=args.results_dir,
                    model_module=args.model_module,
                    device=device,
                    connectivity=args.connectivity,
                    total_steps_override=args.total_steps,
                    save_every_override=args.save_every,
                    max_trajectories=args.max_trajectories,
                    noise_scale=args.noise_scale,
                )
                done += 1
                print(f"[Progress] {done}/{total} runs done.\n")

    print("[All done] Full sweep complete.")
    print(f"Results in: {args.results_dir}")
    print("Next: ./scripts/collect_and_report.sh")


if __name__ == "__main__":
    main()