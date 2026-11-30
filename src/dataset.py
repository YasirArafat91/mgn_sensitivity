"""
src/dataset.py
--------------
Loads DeepMind MeshGraphNet TFRecord datasets and converts them to
PyTorch tensors with a swappable GraphBuilder for connectivity.

Parsing follows meshgraphnets/dataset.py exactly:
  - Single {split}.tfrecord file per split (train / valid / test)
  - VarLenFeature(tf.string) + decode_raw + reshape from meta.json
  - static fields are stored at their native shape [N, F] — NOT tiled
    (tiling was the primary cause of OOM: 600× memory amplification)
  - dynamic_varlen fields (e.g. cells) are parsed as RaggedTensor
    then skipped — kNN GraphBuilder does not need mesh cells

Frames are extracted lazily in __getitem__ (not pre-allocated at init)
to avoid doubling peak memory during dataset construction.

Each __getitem__ returns:
    node_features  [N, F_node]   dynamic field + 9-D node-type one-hot
    edge_index     [2, E]
    edge_attr      [E, D+1]
    target         [N, T_out]    velocity change (CFD) or acceleration (cloth)
    node_type      [N]           integer node-type ids for loss masking
    cur_field      [N, T_out]    current absolute field (velocity / world_pos)
    prev_field     [N, T_out]    previous world_pos — cloth only (absent for CFD)
    pos            [N, D]
"""

from __future__ import annotations

import functools
import json
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.common import NodeType
from src.graph_builder import GraphBuilder, mesh_edges_from_cells


# ---------------------------------------------------------------------------
# Constants (mirrors meshgraphnets/common.py)
# ---------------------------------------------------------------------------

NODE_TYPE_SIZE = int(NodeType.SIZE)   # 9
NORMAL         = int(NodeType.NORMAL) # 0 — only these nodes get training noise


# ---------------------------------------------------------------------------
# Per-dataset field specs
# ---------------------------------------------------------------------------
# noise_scale / noise_gamma match the (noise, gamma) values DeepMind uses per
# model family in meshgraphnets/run_model.py::PARAMETERS ('cfd' vs 'cloth').

DATASET_SPECS = {
    "airfoil": {
        "dynamic_field": "velocity",        # [T, N, 2] — input feature + target base
        "target_type":   "velocity_change", # predict Δv  (matches cfd_model.py)
        "pos_field":     "mesh_pos",
        # Airfoil velocities are O(100) m/s with per-step |Δv| ≈ 2 m/s, so
        # cylinder_flow's 0.02 is ~1% of one step's change — effectively no
        # noise (output-normalizer std came out 1.94 = raw Δv). 10.0 follows
        # the MeshGraphNets paper's Airfoil velocity noise and restores the
        # noise/Δv ratio (~5×) cylinder_flow trains with (0.02 / 0.0026 ≈ 8×).
        "noise_scale":   10.0,
        "noise_gamma":   1.0,
    },
    "cylinder_flow": {
        "dynamic_field": "velocity",        # [T, N, 2]
        "target_type":   "velocity_change",
        "pos_field":     "mesh_pos",
        "noise_scale":   0.02,
        "noise_gamma":   1.0,
    },
    "flag_simple": {
        "dynamic_field": "world_pos",       # [T, N, 3] — deformed position
        "target_type":   "acceleration",    # predict Δ²x via Verlet (matches cloth_model.py)
        "pos_field":     "mesh_pos",        # 2-D parametric/UV mesh coordinates (static)
        "noise_scale":   0.003,
        "noise_gamma":   0.1,
    },
    "deforming_plate": {
        "dynamic_field": "world_pos",       # [T, N, 3] — deformed position (tetrahedral mesh)
        "target_type":   "acceleration",    # predict Δ²x via Verlet — same Lagrangian
                                            # world_pos/prev_world_pos structure as cloth
                                            # (DeepMind's public repo ships no standalone
                                            # plastic_model.py; reuses cloth's noise recipe
                                            # here since both are position-integrated meshes,
                                            # unlike the velocity-integrated CFD family)
        "pos_field":     "mesh_pos",        # 3-D reference (rest) mesh coordinates (static)
        "noise_scale":   0.003,
        "noise_gamma":   0.1,
    },
}


# ---------------------------------------------------------------------------
# TFRecord loader
# ---------------------------------------------------------------------------

def _load_trajectories(
    data_dir:         str,
    split:            str,
    meta:             dict,
    max_trajectories: Optional[int] = None,
) -> list[dict]:
    """
    Parse trajectories from {data_dir}/{split}.tfrecord.

    Static fields are stored at their original shape [N, F] — NOT tiled to
    [T, N, F].  __getitem__ detects static vs dynamic by ndim and handles
    indexing accordingly.  This avoids the 600× memory amplification of
    the original code.

    max_trajectories: when set, only the first N trajectories are decoded
    (via tf.data.Dataset.take) — avoids reading the full tfrecord for pilots.
    """
    try:
        import tensorflow as tf
    except ImportError:
        raise ImportError(
            "tensorflow-cpu is required to load the DeepMind datasets.\n"
            "Install with:  pip install tensorflow-cpu"
        )

    tfrecord_path = os.path.join(data_dir, f"{split}.tfrecord")
    if not os.path.exists(tfrecord_path):
        raise FileNotFoundError(
            f"TFRecord file not found: {tfrecord_path}\n"
            f"Expected layout:  {{data_dir}}/train.tfrecord, valid.tfrecord, test.tfrecord"
        )

    def _parse(proto, meta):
        """Port of meshgraphnets/dataset.py::_parse — static fields not tiled."""
        feature_lists = {k: tf.io.VarLenFeature(tf.string)
                         for k in meta["field_names"]}
        features = tf.io.parse_single_example(proto, feature_lists)
        out = {}
        for key, field in meta["features"].items():
            data = tf.io.decode_raw(features[key].values, getattr(tf, field["dtype"]))
            data = tf.reshape(data, field["shape"])
            if field["type"] == "static":
                data = tf.squeeze(data, axis=0)  # [1, N, F] → [N, F]
            elif field["type"] == "dynamic_varlen":
                length = tf.io.decode_raw(features["length_" + key].values, tf.int32)
                length = tf.reshape(length, [-1])
                data = tf.RaggedTensor.from_row_lengths(data, row_lengths=length)
            elif field["type"] != "dynamic":
                raise ValueError(f"Unknown field type '{field['type']}' for key '{key}'")
            out[key] = data
        return out

    ds = tf.data.TFRecordDataset(tfrecord_path,  buffer_size=16 * 1024 * 1024)
    ds = ds.map(functools.partial(_parse, meta=meta), num_parallel_calls=8)
    if max_trajectories is not None:
        ds = ds.take(max_trajectories)

    trajectories = []
    for traj in ds:
        numpy_traj = {}
        for k, v in traj.items():
            if hasattr(v, "flat_values"):
                # RaggedTensor (cells) — not used by kNN GraphBuilder; skip.
                continue
            numpy_traj[k] = v.numpy()
        trajectories.append(numpy_traj)
    return trajectories


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class MeshDataset(Dataset):
    """
    Parameters
    ----------
    data_dir         : path to dataset root, e.g. 'data/airfoil'
                       Must contain meta.json and {split}.tfrecord
    dataset_name     : 'airfoil' | 'cylinder_flow' | 'flag_simple'
    split            : 'train' | 'valid' | 'test'
    graph_builder    : GraphBuilder instance (determines connectivity)
    fraction         : (0, 1] fraction of loaded trajectories to use
    seed             : RNG seed for subsampling
    max_trajectories : hard cap on trajectories decoded from the TFRecord
                       (applied before fraction, via tf.data.Dataset.take;
                       useful for pilots to avoid reading the whole file)
    add_noise        : inject Gaussian training noise (DeepMind recipe —
                       meshgraphnets/dataset.py::split_and_preprocess).
                       Only ever applied when split == 'train'.
    """

    def __init__(
        self,
        data_dir:          str,
        dataset_name:      str,
        split:             str                    = "train",
        graph_builder:     Optional[GraphBuilder] = None,
        fraction:          float                  = 1.0,
        seed:              int                    = 0,
        max_trajectories:  Optional[int]          = None,
        add_noise:         bool                   = True,
        noise_scale:       Optional[float]        = None,
    ):
        if dataset_name not in DATASET_SPECS:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                f"Choose from {list(DATASET_SPECS.keys())}."
            )

        self.spec          = dict(DATASET_SPECS[dataset_name])
        if noise_scale is not None:
            self.spec["noise_scale"] = float(noise_scale)
        self.graph_builder = graph_builder or GraphBuilder({"type": "knn", "k": 6})
        self.split         = split
        self.add_noise     = add_noise and split == "train"
        self._noise_rng    = np.random.default_rng(seed)

        meta_path = os.path.join(data_dir, "meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"meta.json not found: {meta_path}")
        with open(meta_path) as f:
            meta = json.load(f)

        trajs = _load_trajectories(
            data_dir, split, meta, max_trajectories=max_trajectories
        )

        if fraction < 1.0:
            rng = np.random.default_rng(seed)
            n   = max(1, int(len(trajs) * fraction))
            idx = rng.choice(len(trajs), size=n, replace=False)
            trajs = [trajs[i] for i in sorted(idx)]

        self.trajectories = trajs

        # Lazily populated, one entry per trajectory index — mesh baseline
        # only (self.graph_builder.type == "mesh"). Cells are static per
        # trajectory, so the cells → edge_index conversion (dedup over all
        # triangles/tets) is done once per trajectory, not once per frame.
        self._mesh_edge_cache: dict[int, torch.Tensor] = {}

        # Build flat (traj_idx, frame_t) index — O(total_frames) integers only.
        # range(1, T-1): start at 1 so t-1 always exists (needed for cloth
        # velocity = world_pos[t]-world_pos[t-1]); end at T-2 so t+1 exists.
        spec = self.spec
        self._frame_index: list[tuple[int, int]] = []
        for ti, traj in enumerate(self.trajectories):
            T = traj[spec["dynamic_field"]].shape[0]
            for t in range(1, T - 1):
                self._frame_index.append((ti, t))

        print(
            f"[Dataset] {dataset_name}/{split}: "
            f"{len(self.trajectories)} trajectories → {len(self._frame_index)} frames"
        )

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._frame_index)

    # ------------------------------------------------------------------
    # Rollout ground truth (used by src/evaluate.py::evaluate_dataset)
    # ------------------------------------------------------------------

    def rollout_indices(self, n: int, steps: int) -> list[int]:
        """
        Up to `n` frame indices spread evenly over ALL trajectories and over
        time, restricted to start frames t that have `steps` true future
        frames (t + steps <= T - 1). Deterministic, so every validation pass
        scores the same rollouts.
        """
        valid = [
            i for i, (ti, t) in enumerate(self._frame_index)
            if t + steps <= self.trajectories[ti][self.spec["dynamic_field"]].shape[0] - 1
        ]
        if not valid or n <= 0:
            return []
        if n >= len(valid):
            return valid
        picks = np.linspace(0, len(valid) - 1, n).round().astype(int)
        return [valid[p] for p in picks]

    def rollout_ground_truth(self, idx: int, steps: int) -> torch.Tensor:
        """
        True dynamic field (velocity for CFD, world_pos for cloth/plate) at
        frames t+1 … t+steps for frame index `idx` → [steps, N, F]. Never
        noised — this is what a rollout from frame t must reproduce.
        """
        ti, t = self._frame_index[idx]
        dyn   = self.trajectories[ti][self.spec["dynamic_field"]]
        return torch.tensor(dyn[t + 1 : t + 1 + steps].astype(np.float32))

    # ------------------------------------------------------------------
    # Training noise (port of meshgraphnets/dataset.py::split_and_preprocess)
    # ------------------------------------------------------------------

    def _apply_noise(
        self,
        dyn_feat: np.ndarray,   # [N, F] current field seen by the model
        target:   np.ndarray,   # [N, F] raw target delta (unnoised)
        nt:       np.ndarray,   # [N] node-type ids
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        DeepMind injects noise ~ N(0, noise_scale) into the *current* dynamic
        field (velocity for CFD, world_pos for cloth) at NORMAL nodes only,
        then partially corrects the target so the model learns to denoise:
            target|field += (1 - gamma) * noise
        Our `dyn_feat`/`target` are already linear transforms of the raw
        field (see class docstring), so adding the same noise draw to both
        and rescaling the target correction by `coeff` reproduces DeepMind's
        recipe exactly:
          - velocity_change : coeff = gamma        (cfd_model.py L74-77)
          - acceleration     : coeff = 1 + gamma    (cloth_model.py L78-82,
                                                       prev|field is unnoised)
        """
        spec  = self.spec
        scale = spec["noise_scale"]
        gamma = spec["noise_gamma"]
        if scale <= 0:
            return dyn_feat, target

        noise = self._noise_rng.normal(0.0, scale, size=dyn_feat.shape).astype(np.float32)
        noise[nt != NORMAL] = 0.0   # don't perturb boundary nodes

        coeff = gamma if spec["target_type"] == "velocity_change" else (1.0 + gamma)
        return dyn_feat + noise, target - coeff * noise

    def _get_mesh_edge_index(self, ti: int, traj: dict) -> torch.Tensor:
        """
        Original DeepMind connectivity for the 'mesh' baseline — derived once
        per trajectory (cells are static) from `cells` via
        graph_builder.mesh_edges_from_cells (which dispatches to
        common.triangles_to_edges / tetrahedra_to_edges by cell arity).
        Cached because a trajectory is visited once per frame during training.
        """
        cached = self._mesh_edge_cache.get(ti)
        if cached is not None:
            return cached
        if "cells" not in traj:
            raise KeyError(
                "GraphBuilder(type='mesh') requires the dataset's 'cells' "
                "field, but it was not found in the loaded trajectory."
            )
        edge_index = mesh_edges_from_cells(traj["cells"])
        self._mesh_edge_cache[ti] = edge_index
        return edge_index

    def __getitem__(self, idx: int) -> dict:
        """
        Lazily extract one (traj, frame) pair and build the graph.

        Returns a dict with keys: node_features, edge_index, edge_attr, target,
        node_type, cur_field, pos  (and prev_field for flag_simple).

        node_features = [dynamic_velocity, node_type_one_hot]
            - CFD:   velocity[t]            (2-D) + one_hot(node_type, 9)
            - cloth: world_pos[t]-pos[t-1]  (3-D) + one_hot(node_type, 9)

        target = delta in original scale (NOT normalized):
            - CFD:   velocity[t+1] - velocity[t]
            - cloth: world_pos[t+1] - 2*world_pos[t] + world_pos[t-1]  (acceleration)

        When self.add_noise (train split only), node_features/target are
        perturbed per _apply_noise before being wrapped as tensors.
        """
        ti, t = self._frame_index[idx]
        traj  = self.trajectories[ti]
        spec  = self.spec

        # --- mesh position (used for graph construction) ---
        pos_raw = traj[spec["pos_field"]]
        pos_arr = pos_raw[t] if pos_raw.ndim == 3 else pos_raw   # [N, D]

        # --- dynamic field: velocity (CFD) or world_pos (cloth) ---
        dyn = traj[spec["dynamic_field"]]   # [T, N, F]

        # --- node-type one-hot (matches cfd_model.py line 43, cloth_model.py line 44) ---
        nt_raw = traj["node_type"]
        nt = (nt_raw[t] if nt_raw.ndim == 3 else nt_raw).reshape(-1).astype(np.int32)
        onehot = np.zeros((nt.shape[0], NODE_TYPE_SIZE), dtype=np.float32)
        onehot[np.arange(nt.shape[0]), np.clip(nt, 0, NODE_TYPE_SIZE - 1)] = 1.0

        # --- node features, target delta, and current field ---
        if spec["target_type"] == "velocity_change":
            # CFD (airfoil / cylinder_flow)
            # node feature : velocity at t  [N, 2]
            # target       : Δv = vel[t+1] - vel[t]  (cfd_model.py line 77)
            dyn_feat  = dyn[t].astype(np.float32)
            target    = (dyn[t + 1] - dyn[t]).astype(np.float32)
            cur_field = dyn[t].astype(np.float32)   # current velocity
            prev_field = None

        else:
            # Cloth (flag_simple)
            # node feature : velocity = world_pos[t] - world_pos[t-1]  [N, 3]
            #                (cloth_model.py line 43)
            # target       : acceleration = pos[t+1] - 2*pos[t] + pos[t-1]
            #                (cloth_model.py line 83)
            dyn_feat   = (dyn[t] - dyn[t - 1]).astype(np.float32)
            target     = (dyn[t + 1] - 2 * dyn[t] + dyn[t - 1]).astype(np.float32)
            cur_field  = dyn[t].astype(np.float32)       # world_pos at t
            prev_field = dyn[t - 1].astype(np.float32)   # world_pos at t-1

        if self.add_noise:
            dyn_feat, target = self._apply_noise(dyn_feat, target, nt)

        node_feat_arr = np.concatenate([dyn_feat, onehot], axis=-1)   # [N, F+9]

        pos           = torch.tensor(pos_arr.astype(np.float32))
        node_features = torch.tensor(node_feat_arr)
        target_t      = torch.tensor(target)
        node_type_t   = torch.tensor(nt, dtype=torch.long)
        cur_field_t   = torch.tensor(cur_field)

        mesh_edge_index = self._get_mesh_edge_index(ti, traj) if self.graph_builder.type == "mesh" else None
        edge_index, edge_attr = self.graph_builder.build(pos, mesh_edge_index, None)

        sample = {
            "node_features": node_features,
            "edge_index":    edge_index,
            "edge_attr":     edge_attr,
            "target":        target_t,
            "node_type":     node_type_t,
            "cur_field":     cur_field_t,
            "pos":           pos,
        }
        if prev_field is not None:
            sample["prev_field"] = torch.tensor(prev_field)
        return sample


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------

def mesh_collate(batch):
    """Returns list of sample dicts — graphs differ in node/edge count."""
    return batch
