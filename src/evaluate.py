"""
src/evaluate.py
---------------
Evaluation utilities for the connectivity sensitivity study.

Public API
----------
  evaluate_rollout(model, sample, rollout_steps, device) -> dict
  evaluate_dataset(model, loader, rollout_steps, device, max_samples) -> dict
  CostTracker(device)  — wraps training steps to measure time + GPU memory
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Per-step metrics
# ---------------------------------------------------------------------------

def rmse(pred: torch.Tensor, true: torch.Tensor) -> float:
    """Root mean squared error across all nodes and output dimensions."""
    return torch.sqrt(((pred - true) ** 2).mean()).item()


def relative_l2(
    pred: torch.Tensor,
    true: torch.Tensor,
    eps:  float = 1e-8,
) -> float:
    """||pred - true||_2 / ||true||_2"""
    return (torch.norm(pred - true) / (torch.norm(true) + eps)).item()


# ---------------------------------------------------------------------------
# Rollout evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_rollout(
    model:         torch.nn.Module,
    sample:        dict,
    rollout_steps: int,
    device:        torch.device,
) -> dict:
    """
    Autoregressively rolls out for `rollout_steps` steps.

    The model predicts a *delta* (velocity change for CFD, acceleration for
    cloth).  The output normalizer is inverted to recover the physical delta,
    which is then integrated to obtain the absolute field.

    CFD integration:
        new_velocity = cur_velocity + output_normalizer.inverse(raw)

    Cloth integration (Verlet):
        new_world_pos = 2*cur_pos - prev_pos + output_normalizer.inverse(raw)

    Each rollout step compares the integrated prediction against the
    ground-truth state at t+1.  For steps 1+ the model is fed its own
    previous output — measuring how far predictions drift from the single
    reference frame at t+1.  A proper per-step trajectory comparison would
    require loading full sequences (not individual frames).

    Returns
    -------
    dict:
        rmse_per_step    list[float]  length = rollout_steps
        rel_l2_per_step  list[float]
        mean_rmse        float
        mean_rel_l2      float
        final_rmse       float
        final_rel_l2     float
    """
    model.eval()

    nf        = sample["node_features"].to(device)
    ei        = sample["edge_index"].to(device)
    ea        = sample["edge_attr"].to(device)
    tgt_delta = sample["target"].to(device)        # delta target at t+1

    cur_field = sample.get("cur_field")
    prev_field = sample.get("prev_field")
    if cur_field is not None:
        cur_field = cur_field.to(device)
    if prev_field is not None:
        prev_field = prev_field.to(device)

    is_cloth  = prev_field is not None
    use_norm  = hasattr(model, "output_normalizer") and model.use_normalizer
    T_out     = tgt_delta.shape[-1]

    # Ground-truth absolute state at t+1 (integrate from reference frame)
    if cur_field is not None:
        if is_cloth:
            gt_field = 2 * cur_field - prev_field + tgt_delta
        else:
            gt_field = cur_field + tgt_delta
    else:
        # Legacy: sample has no cur_field (e.g. synthetic smoke-test data).
        # Fall back to comparing raw model output against tgt_delta directly.
        gt_field = None

    current_nf   = nf.clone()
    current_cur  = cur_field.clone()  if cur_field  is not None else None
    current_prev = prev_field.clone() if prev_field is not None else None

    rmse_steps, rel_l2_steps = [], []

    for _ in range(rollout_steps):
        raw = model(current_nf, ei, ea)

        # Denormalize to recover physical delta
        if use_norm:
            delta = model.output_normalizer.inverse(raw)
        else:
            delta = raw

        if current_cur is not None:
            # Integrate
            if is_cloth:
                new_field = 2 * current_cur - current_prev + delta
            else:
                new_field = current_cur + delta

            ref = gt_field
        else:
            # Synthetic / legacy path — no integration context
            new_field = delta
            ref       = tgt_delta

        rmse_steps.append(rmse(new_field, ref))
        rel_l2_steps.append(relative_l2(new_field, ref))

        # Update node features for next step
        new_nf = current_nf.clone()
        if is_cloth:
            # Cloth node feature is velocity = world_pos[t] - world_pos[t-1]
            new_nf[:, :T_out] = new_field - current_cur
        else:
            # CFD node feature is velocity
            new_nf[:, :T_out] = new_field
        current_nf = new_nf

        # Advance integrator state
        if is_cloth:
            current_prev = current_cur
        current_cur = new_field

    return {
        "rmse_per_step":    rmse_steps,
        "rel_l2_per_step":  rel_l2_steps,
        "mean_rmse":        float(np.mean(rmse_steps)),
        "mean_rel_l2":      float(np.mean(rel_l2_steps)),
        "final_rmse":       rmse_steps[-1],
        "final_rel_l2":     rel_l2_steps[-1],
    }


# ---------------------------------------------------------------------------
# Dataset-level evaluation  (multiple samples → mean ± std)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_dataset(
    model:         torch.nn.Module,
    dataloader,
    rollout_steps: int,
    device:        torch.device,
    max_samples:   int = 50,
) -> dict:
    """
    Rollout evaluation aggregated over multiple samples.

    Returns
    -------
    dict:
        mean_rmse      float
        std_rmse       float
        mean_rel_l2    float
        std_rel_l2     float
        rmse_curve     list[float]  length = rollout_steps  (mean across samples)
        rel_l2_curve   list[float]
        n_samples      int
    """
    all_rmse, all_rel_l2 = [], []
    rmse_curves, rel_l2_curves = [], []

    n = 0
    for batch in dataloader:
        if n >= max_samples:
            break
        sample = batch[0] if isinstance(batch, list) else batch
        result = evaluate_rollout(model, sample, rollout_steps, device)
        all_rmse.append(result["mean_rmse"])
        all_rel_l2.append(result["mean_rel_l2"])
        rmse_curves.append(result["rmse_per_step"])
        rel_l2_curves.append(result["rel_l2_per_step"])
        n += 1

    return {
        "mean_rmse":    float(np.mean(all_rmse)),
        "std_rmse":     float(np.std(all_rmse)),
        "mean_rel_l2":  float(np.mean(all_rel_l2)),
        "std_rel_l2":   float(np.std(all_rel_l2)),
        "rmse_curve":   np.mean(rmse_curves, axis=0).tolist(),
        "rel_l2_curve": np.mean(rel_l2_curves, axis=0).tolist(),
        "n_samples":    n,
    }


# ---------------------------------------------------------------------------
# Compute cost tracker
# ---------------------------------------------------------------------------

class CostTracker:
    """
    Measures per-step wall time and peak GPU memory.

    Usage:
        tracker = CostTracker(device)
        with tracker.measure():
            loss.backward()
            optimizer.step()
        print(tracker.summary())
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.times:         list[float] = []
        self.peak_memory_mb: float      = 0.0

    class _Context:
        def __init__(self, parent: "CostTracker"):
            self.parent = parent

        def __enter__(self):
            if self.parent.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.parent.device)
            self.t0 = time.perf_counter()

        def __exit__(self, *_):
            self.parent.times.append(time.perf_counter() - self.t0)
            if self.parent.device.type == "cuda":
                self.parent.peak_memory_mb = max(
                    self.parent.peak_memory_mb,
                    torch.cuda.max_memory_allocated(self.parent.device) / 1e6,
                )

    def measure(self) -> "_Context":
        return self._Context(self)

    def summary(self) -> dict:
        if not self.times:
            return {}
        return {
            "mean_step_time_s": float(np.mean(self.times[-100:])),
            "peak_memory_mb":   self.peak_memory_mb,
            "total_steps":      len(self.times),
        }
