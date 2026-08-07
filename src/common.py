"""
src/common.py
--------------
PyTorch port of meshgraphnets/common.py — kept as a faithful mirror of the
original DeepMind TF1 code so the two implementations can be diffed directly.

NodeType is the single source of truth for node-type ids used across the
sensitivity study (dataset.py's noise masking, train.py's loss masking).

triangles_to_edges / tetrahedra_to_edges / cells_to_edges give the 'mesh'
GraphBuilder baseline its edges: DeepMind's own connectivity, derived from
the mesh cells (triangles for airfoil/cylinder_flow/flag_simple, tetrahedra
for deforming_plate — DeepMind's public repo only ships the triangle case;
tetrahedra_to_edges generalizes it for the volumetric dataset).
"""

from __future__ import annotations

import enum

import torch


class NodeType(enum.IntEnum):
    NORMAL = 0
    OBSTACLE = 1
    AIRFOIL = 2
    HANDLE = 3
    INFLOW = 4
    OUTFLOW = 5
    WALL_BOUNDARY = 6
    SIZE = 9


def _dedup_bidirectional(edges: torch.Tensor) -> torch.Tensor:
    """
    edges: [K, 2] node-index pairs, both directions of the same undirected
    edge may appear (and may repeat across cells that share it).

    Sorts each pair to (max, min) so both directions collapse to the same
    row, deduplicates via torch.unique(dim=0) (the PyTorch equivalent of
    the original's int64-bitcast trick), then re-expands to two-way
    connectivity.

    Returns edge_index [2, 2*U] (src, dst), matching this project's
    edge_index convention (see graph_builder.py::_knn_edges).
    """
    receivers, _ = torch.min(edges, dim=1)
    senders, _ = torch.max(edges, dim=1)
    packed = torch.stack([senders, receivers], dim=1)
    unique_edges = torch.unique(packed, dim=0)
    senders, receivers = unique_edges[:, 0], unique_edges[:, 1]
    return torch.stack(
        [torch.cat([senders, receivers], dim=0),
         torch.cat([receivers, senders], dim=0)],
        dim=0,
    )


def triangles_to_edges(faces: torch.Tensor) -> torch.Tensor:
    """PyTorch port of meshgraphnets/common.py::triangles_to_edges.

    Args
        faces  [F, 3]  triangle node indices

    Returns
        edge_index  [2, 2*U]  deduplicated, two-way connectivity
    """
    edges = torch.cat(
        [faces[:, 0:2],
         faces[:, 1:3],
         torch.stack([faces[:, 2], faces[:, 0]], dim=1)],
        dim=0,
    )
    return _dedup_bidirectional(edges)


def tetrahedra_to_edges(cells: torch.Tensor) -> torch.Tensor:
    """Generalization of triangles_to_edges to tetrahedra (deforming_plate).

    Args
        cells  [C, 4]  tetrahedron node indices

    Returns
        edge_index  [2, 2*U]  deduplicated, two-way connectivity
    """
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    edges = torch.cat([cells[:, [i, j]] for i, j in pairs], dim=0)
    return _dedup_bidirectional(edges)


def cells_to_edges(cells: torch.Tensor) -> torch.Tensor:
    """Dispatches to triangles_to_edges or tetrahedra_to_edges by cell arity."""
    arity = cells.shape[-1]
    if arity == 3:
        return triangles_to_edges(cells)
    if arity == 4:
        return tetrahedra_to_edges(cells)
    raise ValueError(
        f"Unsupported cell arity {arity}; expected 3 (triangles) or 4 (tetrahedra)."
    )
