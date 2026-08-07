"""
src/graph_builder.py
--------------------
Builds graph connectivity for the MeshGraphNet sensitivity study.

Supported types
---------------
  'mesh'  — original DeepMind mesh edges (baseline) — derived from the
            dataset's `cells` (triangles or tetrahedra) via
            common.cells_to_edges, i.e. the same connectivity
            meshgraphnets/common.py::triangles_to_edges would produce.
  'knn'   — k-nearest-neighbour graph built from node positions

Public API
----------
  builder = GraphBuilder({"type": "knn", "k": 6})
  edge_index, edge_attr = builder.build(pos, mesh_edge_index, mesh_edge_attr)
  stats = graph_stats(pos, edge_index)

  # 'mesh' baseline, starting from raw dataset cells:
  mesh_edge_index = mesh_edges_from_cells(cells, device=pos.device)
  edge_index, edge_attr = GraphBuilder({"type": "mesh"}).build(pos, mesh_edge_index)
"""

from __future__ import annotations
from typing import Optional, Tuple, Union

import numpy as np
import torch
from scipy.spatial import KDTree

from src.common import cells_to_edges


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _knn_edges(pos: torch.Tensor, k: int) -> torch.Tensor:
    """
    k-nearest-neighbour graph via scipy KDTree — O(N log N), not O(N²).

    Args
        pos  [N, D]  node positions (2-D or 3-D)
        k           number of neighbours per node

    Returns
        edge_index  [2, N*k]  directed (src → dst) edges, no self-loops
    """
    pos_np = pos.detach().cpu().numpy()
    N = len(pos_np)
    k = min(k, N - 1)

    tree = KDTree(pos_np)
    # query k+1 neighbours: index 0 is always the node itself
    _, indices = tree.query(pos_np, k=k + 1)
    indices = indices[:, 1:]  # drop self, shape [N, k]

    src = np.repeat(np.arange(N), k)
    dst = indices.reshape(-1)

    return torch.tensor(
        np.stack([src, dst], axis=0), dtype=torch.long, device=pos.device
    )


def mesh_edges_from_cells(
    cells: Union[torch.Tensor, np.ndarray],
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Converts raw dataset `cells` (triangle or tetrahedron node indices, as
    loaded verbatim from meta.json/TFRecord) into deduplicated, two-way
    edge_index — the connectivity the 'mesh' baseline trains on.

    Args
        cells   [C, 3] (triangles) or [C, 4] (tetrahedra), numpy or torch
        device  target device for the returned edge_index

    Returns
        edge_index  [2, 2*U]
    """
    if not torch.is_tensor(cells):
        cells = torch.as_tensor(cells)
    cells = cells.to(dtype=torch.long)
    edge_index = cells_to_edges(cells)
    return edge_index.to(device) if device is not None else edge_index


def _build_edge_attr(pos: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """
    Edge features: relative displacement (dx, dy[, dz]) + Euclidean distance.
    Matches the convention in the original MeshGraphNet paper.

    Returns  [E, D+1]
    """
    src, dst = edge_index
    rel  = pos[src] - pos[dst]              # [E, D]  sender − receiver (matches DeepMind)
    dist = rel.norm(dim=-1, keepdim=True)   # [E, 1]
    return torch.cat([rel, dist], dim=-1)   # [E, D+1]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class GraphBuilder:
    """
    Wraps graph construction strategy behind a unified .build() interface.

    Parameters
    ----------
    cfg : dict
        type : 'mesh' | 'knn'
        k    : (knn only) number of nearest neighbours
    """

    VALID_TYPES = {"mesh", "knn"}

    def __init__(self, cfg: dict):
        self.type = cfg.get("type", "mesh")
        if self.type not in self.VALID_TYPES:
            raise ValueError(
                f"Unknown connectivity type '{self.type}'. "
                f"Choose from {self.VALID_TYPES}."
            )
        self.k = int(cfg.get("k", 6))

    # ------------------------------------------------------------------

    def build(
        self,
        pos:             torch.Tensor,
        mesh_edge_index: torch.Tensor,
        mesh_edge_attr:  Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build edge_index and edge_attr for one graph sample.

        Args
            pos              [N, D]   node positions
            mesh_edge_index  [2, E]   original mesh connectivity
            mesh_edge_attr   [E, F]   original mesh edge features (optional)

        Returns
            edge_index  [2, E']
            edge_attr   [E', D+1]
        """
        if self.type == "mesh":
            edge_index = mesh_edge_index
            edge_attr  = (
                mesh_edge_attr
                if mesh_edge_attr is not None
                else _build_edge_attr(pos, edge_index)
            )

        elif self.type == "knn":
            edge_index = _knn_edges(pos, self.k)
            edge_attr  = _build_edge_attr(pos, edge_index)

        return edge_index, edge_attr

    def __repr__(self) -> str:
        if self.type == "knn":
            return f"GraphBuilder(type=knn, k={self.k})"
        return f"GraphBuilder(type={self.type})"


# ---------------------------------------------------------------------------
# Module-level convenience function (used by run_connectivity.py)
# ---------------------------------------------------------------------------

def build_knn_graph(
    pos: torch.Tensor,
    k:   int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a k-NN graph from node positions and return (edge_index, edge_attr)."""
    edge_index = _knn_edges(pos, k)
    edge_attr  = _build_edge_attr(pos, edge_index)
    return edge_index, edge_attr


# ---------------------------------------------------------------------------
# Graph statistics  (logged per run for the paper's density table)
# ---------------------------------------------------------------------------

def graph_stats(pos: torch.Tensor, edge_index: torch.Tensor) -> dict:
    """
    Basic graph statistics for logging.

    Returns
    -------
    dict with keys:
        num_nodes   N
        num_edges   E
        density     E / N   (edges per node)
        avg_degree  mean out-degree
        max_degree  max out-degree
    """
    N = pos.shape[0]
    E = edge_index.shape[1]

    degrees = torch.zeros(N, dtype=torch.long, device=pos.device)
    degrees.scatter_add_(
        0, edge_index[0],
        torch.ones(E, dtype=torch.long, device=pos.device),
    )

    return {
        "num_nodes":  int(N),
        "num_edges":  int(E),
        "density":    float(E / N),
        "avg_degree": float(degrees.float().mean().item()),
        "max_degree": int(degrees.max().item()),
    }
