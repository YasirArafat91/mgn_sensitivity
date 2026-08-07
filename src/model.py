"""
src/model.py
------------
PyTorch Encode-Process-Decode MeshGraphNet — faithful port of:
  meshgraphnets/core_model.py    → GraphNetBlock, EncodeProcessDecode
  meshgraphnets/normalization.py → OnlineNormalizer

Multi-edge-set support mirrors the reference exactly:
  - Each EdgeSet gets its own MLP with independent weights (core_model.py:40)
  - Node update concatenates [node_feat, agg_set0, agg_set1, ...] (core_model.py:46-52)
  - Node MLP input size = (1 + num_edge_sets) × latent_size
  - One encoder MLP per edge set (core_model.py:103-105)

For the single-edge study (k-NN only) the behaviour is identical to a standard
MPNN.  Extra edge sets can be passed via MeshGraphNet.forward(extra_edge_sets=...)
without any change to the training loop.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# OnlineNormalizer  (ports meshgraphnets/normalization.py)
# ---------------------------------------------------------------------------

class OnlineNormalizer(nn.Module):
    def __init__(
        self,
        size:              int,
        max_accumulations: int   = 10 ** 6,
        std_epsilon:       float = 1e-8,
    ):
        super().__init__()
        self.max_accumulations = max_accumulations
        self.std_epsilon       = std_epsilon
        self.register_buffer("acc_count",  torch.zeros(1))
        self.register_buffer("n_accum",    torch.zeros(1))
        self.register_buffer("acc_sum",    torch.zeros(size))
        self.register_buffer("acc_sum_sq", torch.zeros(size))

    def forward(self, x: torch.Tensor, accumulate: bool = True) -> torch.Tensor:
        if accumulate and self.training and (self.n_accum < self.max_accumulations):
            with torch.no_grad():
                xf = x.float()
                self.acc_count  += xf.shape[0]
                self.acc_sum    += xf.sum(dim=0)
                self.acc_sum_sq += (xf ** 2).sum(dim=0)
                self.n_accum    += 1
        mean = self._mean().to(x.dtype)
        std  = self._std().to(x.dtype)
        return (x - mean) / std

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._std().to(x.dtype) + self._mean().to(x.dtype)

    def _mean(self) -> torch.Tensor:
        return self.acc_sum / self.acc_count.clamp(min=1.0)

    def _std(self) -> torch.Tensor:
        mean = self._mean()
        var  = (self.acc_sum_sq / self.acc_count.clamp(min=1.0)) - mean ** 2
        return var.clamp(min=0.0).sqrt().clamp(min=self.std_epsilon)


# ---------------------------------------------------------------------------
# MLP factory  (ports EncodeProcessDecode._make_mlp)
# ---------------------------------------------------------------------------

def _make_mlp(
    in_size:        int,
    latent_size:    int,
    out_size:       int,
    num_mlp_layers: int,
    layer_norm:     bool = True,
) -> nn.Sequential:
    """
    Matches DeepMind's _make_mlp:
      widths = [latent]*num_layers + [out]   (core_model.py:92)
    Port adds the explicit in_size:
      widths = [in] + [latent]*num_layers + [out]
    ReLU between layers, no activation on final layer, optional LayerNorm.
    """
    widths = [in_size] + [latent_size] * num_mlp_layers + [out_size]
    layers: list[nn.Module] = []
    for i in range(len(widths) - 1):
        layers.append(nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            layers.append(nn.ReLU())
    if layer_norm:
        layers.append(nn.LayerNorm(out_size))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# EdgeSet  (mirrors core_model.EdgeSet namedtuple)
# ---------------------------------------------------------------------------

# Lightweight container passed through the forward methods.
# Using a plain tuple (edge_index, edge_features) to avoid overhead.
# Type alias for clarity:
#   EdgeSetTensor = tuple[Tensor[2,E], Tensor[E,L]]


# ---------------------------------------------------------------------------
# GraphNetBlock  (ports meshgraphnets/core_model.py::GraphNetBlock)
# ---------------------------------------------------------------------------

class GraphNetBlock(nn.Module):
    """
    Multi-Edge Interaction Network with residual connections.

    Mirrors core_model.GraphNetBlock._build:
      1. For each edge set: new_e = edge_mlp(cat(v[src], v[dst], e))
                            + e  [residual]   (core_model.py:70-71)
      2. Node update:  agg_k = unsorted_segment_sum(new_e_k, receivers)
                       new_v = node_mlp(cat(v, agg_0, agg_1, ...))
                               + v  [residual]  (core_model.py:69)

    Each edge set has its own MLP with independent weights (core_model.py:40 —
    the variable_scope per edge_set.name gives each set separate parameters).
    Node MLP input = (1 + num_edge_sets) × latent_size.
    """

    def __init__(
        self,
        latent_size:    int,
        num_mlp_layers: int,
        num_edge_sets:  int = 1,
    ):
        super().__init__()
        L = latent_size
        # One MLP per edge set — independent weights, same architecture
        self.edge_mlps = nn.ModuleList([
            _make_mlp(3 * L, L, L, num_mlp_layers, layer_norm=True)
            for _ in range(num_edge_sets)
        ])
        # Node MLP: node_feat + one aggregation per edge set
        self.node_mlp = _make_mlp(
            (1 + num_edge_sets) * L, L, L, num_mlp_layers, layer_norm=True
        )

    def forward(
        self,
        node_feat:  torch.Tensor,                                    # [N, L]
        edge_sets:  list[tuple[torch.Tensor, torch.Tensor]],         # [(ei [2,E], ef [E,L]), ...]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Returns (new_node_feat [N,L], list of new_edge_feat [E,L]).
        """
        N = node_feat.shape[0]
        new_edge_feats: list[torch.Tensor] = []

        # --- edge update (one MLP per set) ---
        for (edge_index, edge_feat), edge_mlp in zip(edge_sets, self.edge_mlps):
            src, dst = edge_index
            e_in  = torch.cat([node_feat[src], node_feat[dst], edge_feat], dim=-1)
            new_e = edge_mlp(e_in) + edge_feat   # residual
            new_edge_feats.append(new_e)

        # --- node update (aggregate all edge sets, then one shared MLP) ---
        aggs: list[torch.Tensor] = []
        for (edge_index, _), new_e in zip(edge_sets, new_edge_feats):
            _, dst = edge_index
            agg = torch.zeros(N, new_e.shape[-1],
                              device=node_feat.device, dtype=node_feat.dtype)
            agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(new_e), new_e)
            aggs.append(agg)

        v_in  = torch.cat([node_feat] + aggs, dim=-1)
        new_v = self.node_mlp(v_in) + node_feat   # residual

        return new_v, new_edge_feats


# ---------------------------------------------------------------------------
# EncodeProcessDecode  (ports meshgraphnets/core_model.py::EncodeProcessDecode)
# ---------------------------------------------------------------------------

class EncodeProcessDecode(nn.Module):
    """
    Encode-Process-Decode with multi-edge-set support.

    Encoder: one MLP per edge set (core_model.py:103-105) + one for nodes.
    Processor: message_passing_steps × GraphNetBlock.
    Decoder: single MLP on node features, no LayerNorm (core_model.py:111).
    """

    def __init__(
        self,
        node_input_size:       int,
        edge_input_sizes:      list[int],   # one entry per edge set
        latent_size:           int,
        num_mlp_layers:        int,
        message_passing_steps: int,
        output_size:           int,
    ):
        super().__init__()
        L              = latent_size
        num_edge_sets  = len(edge_input_sizes)

        self.node_encoder = _make_mlp(node_input_size, L, L, num_mlp_layers, layer_norm=True)

        # One encoder MLP per edge set (independent weights — mirrors per-set
        # variable scopes in core_model.py encoder)
        self.edge_encoders = nn.ModuleList([
            _make_mlp(esz, L, L, num_mlp_layers, layer_norm=True)
            for esz in edge_input_sizes
        ])

        self.blocks = nn.ModuleList([
            GraphNetBlock(L, num_mlp_layers, num_edge_sets)
            for _ in range(message_passing_steps)
        ])

        # Decoder — no LayerNorm (core_model.py:111)
        self.decoder = _make_mlp(L, L, output_size, num_mlp_layers, layer_norm=False)

    def forward(
        self,
        node_feat:  torch.Tensor,                              # [N, node_input_size]
        edge_sets:  list[tuple[torch.Tensor, torch.Tensor]],   # [(ei, ef), ...]
    ) -> torch.Tensor:
        # Encode
        v = self.node_encoder(node_feat)
        latent_sets = [
            (ei, enc(ef))
            for (ei, ef), enc in zip(edge_sets, self.edge_encoders)
        ]

        # Process
        for block in self.blocks:
            v, new_feats = block(v, latent_sets)
            latent_sets = [
                (ei, nf)
                for (ei, _), nf in zip(latent_sets, new_feats)
            ]

        # Decode
        return self.decoder(v)   # [N, output_size]


# ---------------------------------------------------------------------------
# MeshGraphNet  (top-level wrapper used by run_connectivity.py)
# ---------------------------------------------------------------------------

class MeshGraphNet(nn.Module):
    """
    Top-level wrapper that exposes the standard single-edge-set interface:
        forward(node_features, edge_index, edge_attr) -> [N, output_size]

    and optionally accepts additional edge sets for multi-edge use:
        forward(node_features, edge_index, edge_attr,
                extra_edge_sets=[(ei2, ea2), ...])

    Constructor
    -----------
    edge_input_size  : int        — size of the primary (k-NN) edge set features
    edge_input_sizes : list[int]  — override to specify sizes for ALL edge sets
                                    (including the primary one); takes precedence
                                    over edge_input_size when provided
    """

    def __init__(
        self,
        message_passing_steps: int         = 15,
        latent_size:           int         = 128,
        num_mlp_layers:        int         = 2,
        output_size:           int         = 2,
        node_input_size:       int         = 11,
        edge_input_size:       int         = 3,
        edge_input_sizes:      list[int] | None = None,   # multi-edge override
        use_normalizer:        bool        = True,
        max_accumulations:     int         = 10 ** 6,
        std_epsilon:           float       = 1e-8,
    ):
        super().__init__()
        self.use_normalizer = use_normalizer

        # Resolve edge set sizes
        _edge_sizes: list[int] = (
            edge_input_sizes if edge_input_sizes is not None else [edge_input_size]
        )
        self._num_edge_sets = len(_edge_sizes)

        if use_normalizer:
            self.node_normalizer   = OnlineNormalizer(node_input_size,  max_accumulations, std_epsilon)
            self.edge_normalizers  = nn.ModuleList([
                OnlineNormalizer(esz, max_accumulations, std_epsilon)
                for esz in _edge_sizes
            ])
            self.output_normalizer = OnlineNormalizer(output_size, max_accumulations, std_epsilon)

        self.network = EncodeProcessDecode(
            node_input_size       = node_input_size,
            edge_input_sizes      = _edge_sizes,
            latent_size           = latent_size,
            num_mlp_layers        = num_mlp_layers,
            message_passing_steps = message_passing_steps,
            output_size           = output_size,
        )

    def forward(
        self,
        node_features:    torch.Tensor,                               # [N, node_input_size]
        edge_index:       torch.Tensor,                               # [2, E]  primary edge set
        edge_attr:        torch.Tensor,                               # [E, edge_input_size]
        extra_edge_sets:  list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """
        Primary edge set is always (edge_index, edge_attr).
        Pass extra_edge_sets=[(ei2, ea2), ...] to activate multi-edge mode.
        """
        if self.use_normalizer:
            nf = self.node_normalizer(node_features)
            primary_ea = self.edge_normalizers[0](edge_attr)
        else:
            nf = node_features
            primary_ea = edge_attr

        edge_sets: list[tuple[torch.Tensor, torch.Tensor]] = [(edge_index, primary_ea)]

        if extra_edge_sets is not None:
            for i, (ei, ea) in enumerate(extra_edge_sets, start=1):
                if self.use_normalizer and i < len(self.edge_normalizers):
                    ea = self.edge_normalizers[i](ea)
                edge_sets.append((ei, ea))

        return self.network(nf, edge_sets)
