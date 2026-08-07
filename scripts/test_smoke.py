"""
scripts/test_smoke.py
---------------------
Smoke test for the MeshGraphNet sensitivity study.
Runs entirely on synthetic data — no TFRecord files required.

Usage:
    python scripts/test_smoke.py              # auto: cuda if available, else cpu
    python scripts/test_smoke.py --device cpu
    python scripts/test_smoke.py --device cuda
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

GREEN = "\033[92m"
RED   = "\033[91m"
BOLD  = "\033[1m"
RESET = "\033[0m"

_passed = 0
_failed = 0


def ok(name: str):
    global _passed
    _passed += 1
    print(f"  {GREEN}PASS{RESET}  {name}")


def fail(name: str, msg: str):
    global _failed
    _failed += 1
    print(f"  {RED}FAIL{RESET}  {name}: {msg}")


def section(title: str):
    print(f"\n{BOLD}{title}{RESET}")


# ---------------------------------------------------------------------------
# Imports under test
# ---------------------------------------------------------------------------

from src.model         import MeshGraphNet, OnlineNormalizer, _make_mlp
from src.graph_builder import GraphBuilder, graph_stats, mesh_edges_from_cells
from src.evaluate      import evaluate_rollout
from src.train         import Trainer
from src.common        import NodeType, triangles_to_edges, tetrahedra_to_edges, cells_to_edges
from src.dataset       import MeshDataset


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class _FakeDataset(Dataset):
    """Fixed synthetic graph, repeated n_samples times."""

    def __init__(self, n_samples=20, n_nodes=30, node_in=11, out=2, k=6):
        self.n      = n_samples
        pos         = torch.rand(n_nodes, 2)
        ei, ea      = GraphBuilder({"type": "knn", "k": k}).build(pos, None, None)
        cur_field   = torch.rand(n_nodes, out)
        self._sample = {
            "node_features": torch.rand(n_nodes, node_in),
            "edge_index":    ei,
            "edge_attr":     ea,
            "target":        torch.rand(n_nodes, out),    # target delta
            "node_type":     torch.zeros(n_nodes, dtype=torch.long),   # all NORMAL
            "cur_field":     cur_field,
            "pos":           pos,
        }

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        return self._sample


def _fake_collate(batch):
    return batch


def _cfg(total_steps: int = 20, use_amp: bool = False) -> dict:
    return {
        "model": {
            "message_passing_steps": 3,
            "latent_size":           16,
            "num_mlp_layers":        2,
            "use_normalizer":        True,
            "max_accumulations":     100,
            "std_epsilon":           1e-8,
        },
        "training": {
            "total_steps":     total_steps,
            "lr":              1e-3,
            "lr_decay_factor": 0.1,
            "lr_decay_steps":  1000,
            "log_every":       total_steps,
            "eval_every":      total_steps,
            "save_every":      total_steps,
            "gradient_clip":   1.0,
            "use_amp":         use_amp,
        },
        "evaluation": {
            "rollout_steps":    3,
            "max_eval_samples": 5,
        },
    }


def _small_model(node_in: int = 11, edge_in: int = 3, out: int = 2) -> MeshGraphNet:
    return MeshGraphNet(
        message_passing_steps=3,
        latent_size=16,
        num_mlp_layers=2,
        output_size=out,
        node_input_size=node_in,
        edge_input_size=edge_in,
    )


def _knn_graph(n_nodes: int = 30, k: int = 6, device: torch.device = torch.device("cpu")):
    pos    = torch.rand(n_nodes, 2, device=device)
    ei, ea = GraphBuilder({"type": "knn", "k": k}).build(pos, None, None)
    return pos, ei, ea


# ===========================================================================
# Tests
# ===========================================================================

def test_mlp_depth(device: torch.device):
    section("1. MLP depth — matches DeepMind core_model.py")
    # Original: widths = [latent]*num_layers + [out]  → num_layers+1 Linear layers
    # Port:     widths = [in] + [latent]*num_layers + [out] → num_layers+1 Linear layers
    for num_layers in (1, 2, 3):
        mlp      = _make_mlp(8, 16, 16, num_layers, layer_norm=True).to(device)
        n_linear = sum(1 for m in mlp if isinstance(m, nn.Linear))
        expected = num_layers + 1
        x        = torch.rand(10, 8, device=device)
        y        = mlp(x)
        name     = f"num_mlp_layers={num_layers} → {expected} Linear layers, output on {y.device.type}"
        if n_linear == expected and y.device.type == device.type:
            ok(name)
        else:
            fail(name, f"got {n_linear} layers, output device={y.device}")


def test_mlp_output_shape(device: torch.device):
    section("2. MLP output shape")
    mlp = _make_mlp(in_size=4, latent_size=16, out_size=8, num_mlp_layers=2).to(device)
    x   = torch.rand(10, 4, device=device)
    y   = mlp(x)
    if tuple(y.shape) == (10, 8) and y.device.type == device.type:
        ok(f"output shape (10, 8) on {device}")
    else:
        fail("output shape", f"shape={tuple(y.shape)} device={y.device}")


def test_normalizer(device: torch.device):
    section("3. OnlineNormalizer — accumulates mean/std")
    norm = OnlineNormalizer(4, max_accumulations=1000).to(device)
    norm.train()
    x = torch.randn(200, 4, device=device) * 3.0 + 5.0
    for _ in range(10):
        norm(x)

    mean_err = (norm._mean() - x.mean(0)).abs().max().item()
    std_err  = (norm._std()  - x.std(0)).abs().max().item()

    if mean_err < 0.05:
        ok(f"mean error {mean_err:.5f} < 0.05  (on {device})")
    else:
        fail("mean accuracy", f"error {mean_err:.5f}")

    if std_err < 0.1:
        ok(f"std  error {std_err:.5f} < 0.10  (on {device})")
    else:
        fail("std accuracy", f"error {std_err:.5f}")

    norm2 = OnlineNormalizer(2, max_accumulations=3).to(device)
    norm2.train()
    for _ in range(10):
        norm2(torch.rand(5, 2, device=device))
    if norm2.n_accum.item() == 3:
        ok("stops accumulating after max_accumulations=3")
    else:
        fail("accumulation cap", f"n_accum={norm2.n_accum.item()}")


def test_graph_builder_knn(device: torch.device):
    section("4. GraphBuilder — knn mode")
    # KDTree runs on CPU internally; pos.device is preserved in returned tensors
    for k in (3, 6, 9):
        pos    = torch.rand(30, 2, device=device)
        _, ei, ea = _knn_graph(30, k, device)
        name   = f"k={k}: ei [2,{30*k}] ea [E,3] on {ei.device.type}"
        if ei.shape == (2, 30 * k) and ea.shape[1] == 3 and ei.device.type == device.type:
            ok(name)
        else:
            fail(name, f"ei={tuple(ei.shape)} ea={tuple(ea.shape)} dev={ei.device}")

    pos, ei, _ = _knn_graph(30, 9, device)
    stats = graph_stats(pos, ei)
    if stats["num_nodes"] == 30 and stats["avg_degree"] == 9.0:
        ok(f"graph_stats: nodes=30  avg_degree=9.0")
    else:
        fail("graph_stats", str(stats))


def test_graph_builder_mesh(device: torch.device):
    section("5. GraphBuilder — mesh passthrough mode")
    N       = 20
    ei_mesh = torch.randint(0, N, (2, 50), device=device)
    ea_mesh = torch.rand(50, 3, device=device)
    builder = GraphBuilder({"type": "mesh"})
    ei_out, ea_out = builder.build(torch.rand(N, 2, device=device), ei_mesh, ea_mesh)
    if torch.equal(ei_out, ei_mesh) and torch.equal(ea_out, ea_mesh):
        ok(f"edges passed through unchanged  (on {device})")
    else:
        fail("mesh passthrough", "edges modified")


def test_forward_shapes(device: torch.device):
    section("6. MeshGraphNet — forward pass output shapes")
    configs = [
        dict(name="airfoil",       node_in=11, edge_in=3, out=2),
        dict(name="cylinder_flow", node_in=11, edge_in=3, out=2),
        dict(name="flag_simple",   node_in=12, edge_in=3, out=3),
    ]
    N = 40
    for cfg in configs:
        model   = _small_model(cfg["node_in"], cfg["edge_in"], cfg["out"]).to(device)
        model.train()
        _, ei, ea = _knn_graph(N, 6, device)
        nf        = torch.rand(N, cfg["node_in"], device=device)
        pred      = model(nf, ei, ea)
        expected  = (N, cfg["out"])
        if tuple(pred.shape) == expected and pred.device.type == device.type:
            ok(f"{cfg['name']}: output {expected} on {pred.device.type}")
        else:
            fail(cfg["name"], f"shape={tuple(pred.shape)} device={pred.device}")


def test_backward(device: torch.device):
    section("7. Backward pass — gradients flow to all parameters")
    model = _small_model().to(device)
    model.train()
    _, ei, ea = _knn_graph(30, 6, device)
    nf        = torch.rand(30, 11, device=device)
    tgt       = torch.rand(30, 2, device=device)
    tgt_norm  = model.output_normalizer(tgt)
    loss      = nn.functional.mse_loss(model(nf, ei, ea), tgt_norm)
    loss.backward()

    missing = [n for n, p in model.named_parameters()
               if p.requires_grad and p.grad is None]
    if not missing:
        ok(f"all gradients present  (loss={loss.item():.4f}  device={device})")
    else:
        fail("backward", f"missing grads: {missing[:3]}")


def test_trainer(device: torch.device):
    section("8. Trainer — 20-step loop + AMP (if CUDA) + checkpoint resume")
    use_amp = device.type == "cuda"
    ds      = _FakeDataset()
    loader  = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=_fake_collate)
    cfg     = _cfg(total_steps=20, use_amp=use_amp)

    with tempfile.TemporaryDirectory() as tmpdir:
        model   = _small_model()
        trainer = Trainer(cfg, model, loader, loader, device, tmpdir, seed=0, save_every=10)
        metrics = trainer.run()

        if "mean_rmse" in metrics and metrics["mean_rmse"] > 0:
            amp_str = "fp16 AMP" if use_amp else "fp32"
            ok(f"20 steps  RMSE={metrics['mean_rmse']:.4f}  precision={amp_str}  device={device}")
        else:
            fail("trainer run", str(metrics))

        ckpts = glob.glob(os.path.join(tmpdir, "checkpoint_step*.pt"))
        if ckpts:
            ok(f"checkpoint_step*.pt written ({len(ckpts)} file(s))")
        else:
            fail("checkpoint save", "no checkpoint_step*.pt found")

        if os.path.exists(os.path.join(tmpdir, "history.json")):
            ok("history.json written")
        else:
            fail("history.json", "not found")

        model2   = _small_model()
        trainer2 = Trainer(_cfg(total_steps=20), model2, loader, loader,
                           device, tmpdir, seed=0, save_every=10)
        resume_path, resume_step = trainer2._find_resume_checkpoint()
        if resume_path is not None and resume_step > 0:
            ok(f"resume detected  checkpoint_step{resume_step}.pt")
        else:
            fail("resume detection", "no checkpoint found in tmpdir")


def test_evaluate_rollout(device: torch.device):
    section("9. evaluate_rollout — 5-step synthetic rollout")
    model    = _small_model().to(device)
    _, ei, ea = _knn_graph(30, 6, device)
    cur      = torch.rand(30, 2, device=device)
    sample   = {
        "node_features": torch.rand(30, 11, device=device),
        "edge_index":    ei,
        "edge_attr":     ea,
        "target":        torch.rand(30, 2, device=device),    # delta target
        "cur_field":     cur,
    }
    result = evaluate_rollout(model, sample, rollout_steps=5, device=device)

    if len(result["rmse_per_step"]) == 5:
        ok(f"5 rollout steps  mean_RMSE={result['mean_rmse']:.4f}  device={device}")
    else:
        fail("rollout steps", f"got {len(result['rmse_per_step'])}")

    if result["mean_rmse"] > 0 and result["mean_rel_l2"] > 0:
        ok("RMSE and RelL2 are positive")
    else:
        fail("metrics positive", str(result))


def test_common_node_type():
    section("10. common.NodeType — matches meshgraphnets/common.py")
    expected = dict(NORMAL=0, OBSTACLE=1, AIRFOIL=2, HANDLE=3, INFLOW=4,
                     OUTFLOW=5, WALL_BOUNDARY=6, SIZE=9)
    mismatches = [name for name, val in expected.items() if int(getattr(NodeType, name)) != val]
    if not mismatches:
        ok(f"all {len(expected)} NodeType values match original enum")
    else:
        fail("NodeType values", f"mismatched: {mismatches}")


def test_triangles_to_edges(device: torch.device):
    section("11. common.triangles_to_edges — single + shared-edge triangles")
    # one triangle (0,1,2) -> undirected edges (0,1),(1,2),(2,0) -> 3 unique, 6 directed
    faces = torch.tensor([[0, 1, 2]], dtype=torch.long, device=device)
    ei = triangles_to_edges(faces)
    undirected = {tuple(sorted(e)) for e in ei.t().tolist()}
    if ei.shape == (2, 6) and undirected == {(0, 1), (1, 2), (0, 2)}:
        ok(f"3 undirected / 6 directed edges  (on {device})")
    else:
        fail("triangles_to_edges", f"shape={tuple(ei.shape)} undirected={undirected}")

    # two triangles sharing edge (1,2): (0,1,2) and (1,2,3) -> 5 unique undirected edges
    faces2 = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long, device=device)
    ei2 = triangles_to_edges(faces2)
    undirected2 = {tuple(sorted(e)) for e in ei2.t().tolist()}
    expected2 = {(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)}
    if ei2.shape == (2, 10) and undirected2 == expected2:
        ok("shared edge deduplicated across two triangles (5 unique / 10 directed)")
    else:
        fail("triangles_to_edges dedup", f"shape={tuple(ei2.shape)} undirected={undirected2}")


def test_tetrahedra_to_edges(device: torch.device):
    section("12. common.tetrahedra_to_edges / cells_to_edges dispatch")
    cells = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device)
    ei = tetrahedra_to_edges(cells)
    undirected = {tuple(sorted(e)) for e in ei.t().tolist()}
    expected = {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
    if ei.shape == (2, 12) and undirected == expected:
        ok(f"6 undirected / 12 directed edges  (on {device})")
    else:
        fail("tetrahedra_to_edges", f"shape={tuple(ei.shape)} undirected={undirected}")

    tri = torch.tensor([[0, 1, 2]], dtype=torch.long, device=device)
    if torch.equal(cells_to_edges(tri), triangles_to_edges(tri)):
        ok("cells_to_edges dispatches arity-3 to triangles_to_edges")
    else:
        fail("cells_to_edges dispatch (triangles)", "mismatch")

    if torch.equal(cells_to_edges(cells), ei):
        ok("cells_to_edges dispatches arity-4 to tetrahedra_to_edges")
    else:
        fail("cells_to_edges dispatch (tetrahedra)", "mismatch")


def test_mesh_baseline_graph_builder(device: torch.device):
    section("13. GraphBuilder(type='mesh') — built from raw cells (the actual baseline)")
    # a unit square split into two triangles: cells (0,1,2) & (0,2,3)
    pos = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], device=device)
    cells = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh_ei = mesh_edges_from_cells(cells, device=device)
    builder = GraphBuilder({"type": "mesh"})
    ei, ea = builder.build(pos, mesh_ei, None)
    undirected = {tuple(sorted(e)) for e in ei.t().tolist()}
    expected = {(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)}
    if ei.shape == (2, 10) and undirected == expected and ea.shape == (10, 3):
        ok(f"quad -> 2 triangles: 5 unique edges, edge_attr [E,3]  (on {device})")
    else:
        fail("mesh baseline from cells",
             f"ei={tuple(ei.shape)} ea={tuple(ea.shape)} undirected={undirected}")


def test_dataset_mesh_edge_cache():
    section("14. MeshDataset._get_mesh_edge_index — per-trajectory caching")
    ds = object.__new__(MeshDataset)
    ds.graph_builder = GraphBuilder({"type": "mesh"})
    ds._mesh_edge_cache = {}
    traj = {"cells": np.array([[0, 1, 2]], dtype=np.int32)}

    ei_first  = ds._get_mesh_edge_index(0, traj)
    cached    = ds._mesh_edge_cache.get(0)
    is_cached = cached is not None and torch.equal(cached, ei_first)
    ei_second = ds._get_mesh_edge_index(0, traj)
    reused    = ei_second is ei_first  # same object -> not recomputed

    if ei_first.shape == (2, 6) and is_cached and reused:
        ok("mesh edges computed once per trajectory and cached")
    else:
        fail("mesh edge cache",
             f"shape={tuple(ei_first.shape)} cached={is_cached} reused={reused}")

    try:
        ds._get_mesh_edge_index(1, {})
        fail("mesh edge cache — missing cells", "expected KeyError, none raised")
    except KeyError:
        ok("raises KeyError when 'cells' is missing from the trajectory")


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto",
                        help="cuda | cpu | auto (default: auto → cuda if available)")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        print(f"{BOLD}MeshGraphNet Smoke Test{RESET}  device={device} ({gpu_name})")
    else:
        print(f"{BOLD}MeshGraphNet Smoke Test{RESET}  device={device}")
    print("=" * 55)

    test_mlp_depth(device)
    test_mlp_output_shape(device)
    test_normalizer(device)
    test_graph_builder_knn(device)
    test_graph_builder_mesh(device)
    test_forward_shapes(device)
    test_backward(device)
    test_trainer(device)
    test_evaluate_rollout(device)
    test_common_node_type()
    test_triangles_to_edges(device)
    test_tetrahedra_to_edges(device)
    test_mesh_baseline_graph_builder(device)
    test_dataset_mesh_edge_cache()

    print(f"\n{'=' * 55}")
    status = f"{GREEN}{_passed} passed{RESET}"
    if _failed:
        status += f"  {RED}{_failed} failed{RESET}"
    print(f"  {status}")
    print(f"{'=' * 55}\n")
    sys.exit(0 if _failed == 0 else 1)


if __name__ == "__main__":
    main()
