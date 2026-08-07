"""
src/train.py
------------
Training loop for the MeshGraphNet connectivity sensitivity study.

Saves to out_dir/:
    history.json          training loss + val metrics at each eval step
    graph_stats.json      connectivity statistics for the paper table
    checkpoint_best.pt    best validation checkpoint
    checkpoint_final.pt   end-of-training checkpoint
"""

from __future__ import annotations

import glob
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common import NodeType
from src.evaluate import CostTracker, evaluate_dataset


class Trainer:
    """
    Parameters
    ----------
    cfg          : full config dict (base.yaml merged with run overrides)
    model        : nn.Module — MeshGraphNet instance
    train_loader : DataLoader over MeshDataset(split='train')
    val_loader   : DataLoader over MeshDataset(split='valid')
    device       : torch.device
    out_dir      : directory where checkpoints + history.json are written
    seed         : random seed for reproducibility
    """

    def __init__(
        self,
        cfg:            dict,
        model:          nn.Module,
        train_loader:   DataLoader,
        val_loader:     DataLoader,
        device:         torch.device,
        out_dir:        str,
        seed:           int = 0,
        save_every:     int | None = None,
    ):
        self.cfg          = cfg
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device       = device
        self.out_dir      = out_dir
        self.seed         = seed
        os.makedirs(out_dir, exist_ok=True)

        t = cfg.get("training", {})
        self.total_steps = t.get("total_steps", 1_000_000)
        self.log_every   = t.get("log_every",   1_000)
        self.eval_every  = t.get("eval_every",  10_000)
        self.save_every  = save_every if save_every is not None else t.get("save_every", 50_000)
        self.grad_clip   = t.get("gradient_clip", 1.0)

        lr           = t.get("lr", 1e-4)
        decay_factor = t.get("lr_decay_factor", 0.1)
        decay_steps  = t.get("lr_decay_steps",  5_000_000)

        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                           foreach=False, fused=False)
        gamma = decay_factor ** (1.0 / decay_steps)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer, gamma=gamma
        )

        # Automatic Mixed Precision — active only on CUDA
        use_amp    = t.get("use_amp", True) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if use_amp else None
        self._amp_dtype = torch.float16 if use_amp else None

        ev = cfg.get("evaluation", {})
        self.rollout_steps    = ev.get("rollout_steps",    50)
        self.max_eval_samples = ev.get("max_eval_samples", 50)

        self.cost_tracker = CostTracker(device)
        self._best_val    = float("inf")
        self._data_iter   = None

        # val_step is a separate index array so plotting val_rmse[i] vs
        # val_step[i] gives the correct x-axis (step arrays differ in length
        # because log_every != eval_every).
        self.history: dict = {
            "step":       [],   # steps at which train loss was logged
            "train_loss": [],
            "val_step":   [],   # steps at which validation was run
            "val_rmse":   [],
            "val_rel_l2": [],
            "cost":       [],
        }

        _amp_str = "fp16 AMP" if use_amp else "fp32"
        print(f"[Trainer] device={device}  precision={_amp_str}")

    # ------------------------------------------------------------------
    # Data iterator
    # ------------------------------------------------------------------

    def _next_batch(self):
        if self._data_iter is None:
            self._data_iter = iter(self.train_loader)
        try:
            return next(self._data_iter)
        except StopIteration:
            self._data_iter = iter(self.train_loader)
            return next(self._data_iter)

    # ------------------------------------------------------------------
    # Loss  (matches DeepMind: normalize target, sum over output dims,
    #        mean over free nodes only)
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        pred:      torch.Tensor,    # [N, output_size]  raw network output
        tgt:       torch.Tensor,    # [N, output_size]  target delta (un-normalized)
        node_type: torch.Tensor | None,   # [N] int — None → no masking
    ) -> torch.Tensor:
        # Normalize target using the output normalizer.
        # When model.training=True the normalizer also accumulates running stats.
        if self.model.use_normalizer:
            tgt_norm = self.model.output_normalizer(tgt)
        else:
            tgt_norm = tgt

        # Sum squared error over output channels (matches DeepMind's reduce_sum
        # over axis=1 before the node-level mean).
        error = ((pred - tgt_norm) ** 2).sum(dim=-1)   # [N]

        # Loss mask: only free nodes receive gradients.
        # NORMAL (free fluid / cloth nodes), OUTFLOW (CFD outflow boundary).
        # For cloth (flag_simple), OUTFLOW nodes don't exist so the mask is
        # equivalent to NORMAL-only, matching cloth_model.py line 87.
        if node_type is not None:
            mask = (node_type == NodeType.NORMAL) | (node_type == NodeType.OUTFLOW)
            if mask.any():
                return error[mask].mean()
        return error.mean()

    # ------------------------------------------------------------------
    # Single training step  (with optional AMP)
    # ------------------------------------------------------------------

    def _step(self, batch) -> float:
        self.model.train()
        sample = batch[0] if isinstance(batch, list) else batch

        nf  = sample["node_features"].to(self.device, non_blocking=True)
        ei  = sample["edge_index"].to(self.device,    non_blocking=True)
        ea  = sample["edge_attr"].to(self.device,     non_blocking=True)
        tgt = sample["target"].to(self.device,        non_blocking=True)

        node_type = sample.get("node_type")
        if node_type is not None:
            node_type = node_type.to(self.device, non_blocking=True)

        self.optimizer.zero_grad()

        with self.cost_tracker.measure():
            if self.scaler is not None:
                with torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    pred = self.model(nf, ei, ea)
                    loss = self._compute_loss(pred, tgt, node_type)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                pred = self.model(nf, ei, ea)
                loss = self._compute_loss(pred, tgt, node_type)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

        # GradScaler may skip optimizer.step() on step 1 (fp16 overflow detection).
        # Suppress the resulting false-positive scheduler ordering warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.scheduler.step()
        return loss.item()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> dict:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        resume_path, start_step = self._find_resume_checkpoint()
        if resume_path:
            loaded_step = self._load_checkpoint(resume_path)
            start_step  = loaded_step
            print(
                f"\n[Trainer] Resuming from {os.path.basename(resume_path)}"
                f" (step {start_step}) | total={self.total_steps}"
                f" | seed={self.seed} | out={self.out_dir}"
            )
        else:
            print(
                f"\n[Trainer] Starting | steps={self.total_steps}"
                f" | seed={self.seed} | out={self.out_dir}"
            )

        recent: list[float] = []

        for step in range(start_step + 1, self.total_steps + 1):
            batch = self._next_batch()
            loss  = self._step(batch)
            recent.append(loss)

            # ---- logging ----
            if step % self.log_every == 0:
                mean_loss = float(np.mean(recent[-self.log_every:]))
                lr_now    = self.scheduler.get_last_lr()[0]
                cost      = self.cost_tracker.summary()
                print(
                    f"  step {step:>8d} | loss {mean_loss:.4e}"
                    f" | lr {lr_now:.2e}"
                    f" | {cost.get('mean_step_time_s', 0):.3f}s/step"
                    f" | mem {cost.get('peak_memory_mb', 0):.0f}MB"
                )
                self.history["step"].append(step)
                self.history["train_loss"].append(mean_loss)
                self.history["cost"].append(cost)

            # ---- validation ----
            if step % self.eval_every == 0:
                metrics = evaluate_dataset(
                    self.model, self.val_loader,
                    self.rollout_steps, self.device,
                    max_samples=self.max_eval_samples,
                )
                print(
                    f"  [VAL] step {step:>8d}"
                    f" | RMSE {metrics['mean_rmse']:.4e} ± {metrics['std_rmse']:.2e}"
                    f" | RelL2 {metrics['mean_rel_l2']:.4e} ± {metrics['std_rel_l2']:.2e}"
                )
                self.history["val_step"].append(step)
                self.history["val_rmse"].append(metrics["mean_rmse"])
                self.history["val_rel_l2"].append(metrics["mean_rel_l2"])

                if metrics["mean_rmse"] < self._best_val:
                    self._best_val = metrics["mean_rmse"]
                    self._save_checkpoint(step, "best")

            # ---- periodic checkpoint ----
            if step % self.save_every == 0:
                self._save_checkpoint(step, f"step{step}")

        # ---- final evaluation ----
        print("\n[Trainer] Training complete. Running final evaluation...")
        final = evaluate_dataset(
            self.model, self.val_loader,
            self.rollout_steps, self.device,
            max_samples=100,
        )
        self.history["final"]        = final
        self.history["cost_summary"] = self.cost_tracker.summary()

        self._save_history()
        self._save_checkpoint(self.total_steps, "final")

        print(
            f"[Trainer] Done | RMSE {final['mean_rmse']:.4e}"
            f" ± {final['std_rmse']:.2e}"
        )
        return final

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _save_checkpoint(self, step: int, tag: str):
        path = os.path.join(self.out_dir, f"checkpoint_{tag}.pt")
        ckpt: dict = {
            "step":                  step,
            "model_state_dict":      self.model.state_dict(),
            "optimizer_state_dict":  self.optimizer.state_dict(),
            "scheduler_state_dict":  self.scheduler.state_dict(),
            "best_val_rmse":         self._best_val,
            "seed":                  self.seed,
            "history":               self.history,
        }
        if self.scaler is not None:
            ckpt["scaler_state_dict"] = self.scaler.state_dict()
        torch.save(ckpt, path)

    def _find_resume_checkpoint(self) -> tuple[str | None, int]:
        """Return (path, step) of the latest step checkpoint, or (None, 0)."""
        pattern  = os.path.join(self.out_dir, "checkpoint_step*.pt")
        matches  = glob.glob(pattern)
        if not matches:
            return None, 0

        def _step_num(p: str) -> int:
            try:
                return int(os.path.basename(p)
                           .replace("checkpoint_step", "")
                           .replace(".pt", ""))
            except ValueError:
                return -1

        matches.sort(key=_step_num)
        path = matches[-1]
        return path, _step_num(path)

    def _load_checkpoint(self, path: str) -> int:
        """Load checkpoint into model/optimizer/scheduler; return the saved step."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self.scaler is not None and "scaler_state_dict" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self._best_val = ckpt.get("best_val_rmse", float("inf"))
        if "history" in ckpt:
            self.history = ckpt["history"]
        return int(ckpt.get("step", 0))

    def _save_history(self):
        path = os.path.join(self.out_dir, "history.json")
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"[Trainer] History saved → {path}")
