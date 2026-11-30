"""
scripts/evaluate_checkpoint.py
------------------------------
Score a trained checkpoint with the ground-truth rollout metric
(src/evaluate.py::evaluate_dataset) on any split — typically the held-out
'test' split after training, or to re-score checkpoints trained before the
rollout metric was fixed.

Writes {run_dir}/eval_{split}_{checkpoint}.json.

Usage:
  python scripts/evaluate_checkpoint.py \
      --run_dir results/airfoil_v2/mesh_baseline_airfoil/seed0 \
      --dataset airfoil --connectivity mesh --split test --checkpoint best
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_connectivity import (  # noqa: E402
    DATASETS, K_VALUES,
    DATASET_OUTPUT_SIZES, DATASET_NODE_INPUT_SIZES, DATASET_EDGE_INPUT_SIZES,
    load_model,
)
from src.dataset       import MeshDataset, mesh_collate  # noqa: E402
from src.evaluate      import evaluate_dataset           # noqa: E402
from src.graph_builder import GraphBuilder               # noqa: E402
from torch.utils.data  import DataLoader                 # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a MeshGraphNet checkpoint")
    p.add_argument("--run_dir",       required=True,
                   help="Directory holding checkpoint_{best,final}.pt")
    p.add_argument("--dataset",       required=True, choices=DATASETS)
    p.add_argument("--connectivity",  default="knn", choices=["knn", "mesh"])
    p.add_argument("--k",             type=int, default=None, choices=K_VALUES)
    p.add_argument("--split",         default="test", choices=["train", "valid", "test"])
    p.add_argument("--checkpoint",    default="best", choices=["best", "final"])
    p.add_argument("--rollout_steps", type=int, default=None,
                   help="Default: base.yaml evaluation.rollout_steps")
    p.add_argument("--max_samples",   type=int, default=100)
    p.add_argument("--max_trajectories", type=int, default=None)
    p.add_argument("--data_dir",      default="data")
    p.add_argument("--base_config",   default="configs/base.yaml")
    p.add_argument("--model_module",  default="src.model")
    p.add_argument("--device",        default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    if args.connectivity == "knn" and args.k is None:
        sys.exit("--k is required with --connectivity knn")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    # Initialise CUDA before TensorFlow's reader threads (see run_connectivity.py).
    if device.type == "cuda":
        torch.zeros(1, device=device)

    with open(args.base_config) as f:
        cfg = yaml.safe_load(f)
    rollout_steps = args.rollout_steps or cfg.get("evaluation", {}).get("rollout_steps", 50)

    ckpt_path = os.path.join(args.run_dir, f"checkpoint_{args.checkpoint}.pt")
    if not os.path.isfile(ckpt_path):
        sys.exit(f"checkpoint not found: {ckpt_path}")

    model = load_model(
        args.model_module, cfg, DATASET_OUTPUT_SIZES[args.dataset],
        node_input_size = DATASET_NODE_INPUT_SIZES[args.dataset],
        edge_input_size = DATASET_EDGE_INPUT_SIZES[args.dataset],
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    builder = (
        GraphBuilder({"type": "mesh"}) if args.connectivity == "mesh"
        else GraphBuilder({"type": "knn", "k": args.k})
    )
    ds = MeshDataset(
        os.path.join(args.data_dir, args.dataset), args.dataset,
        split=args.split, graph_builder=builder, add_noise=False,
        max_trajectories=args.max_trajectories,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=mesh_collate, num_workers=0)

    print(f"[Eval] {ckpt_path} (step {ckpt.get('step')}) | split={args.split}"
          f" | rollout_steps={rollout_steps} | max_samples={args.max_samples}")
    metrics = evaluate_dataset(model, loader, rollout_steps, device,
                               max_samples=args.max_samples)

    out = {
        "checkpoint":    ckpt_path,
        "step":          ckpt.get("step"),
        "dataset":       args.dataset,
        "connectivity":  args.connectivity,
        "k":             args.k,
        "split":         args.split,
        "rollout_steps": rollout_steps,
        **metrics,
    }
    out_path = os.path.join(args.run_dir, f"eval_{args.split}_{args.checkpoint}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"[Eval] RMSE {metrics['mean_rmse']:.4e} ± {metrics['std_rmse']:.2e}"
          f" | RelL2 {metrics['mean_rel_l2']:.4e} ± {metrics['std_rel_l2']:.2e}"
          f" | step-1 RMSE {metrics['rmse_curve'][0]:.4e}"
          f" | step-{len(metrics['rmse_curve'])} RMSE {metrics['rmse_curve'][-1]:.4e}")
    print(f"[Eval] wrote {out_path}")


if __name__ == "__main__":
    main()
