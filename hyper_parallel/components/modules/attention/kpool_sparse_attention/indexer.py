# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Model-specific differentiable index projections and causal pooled routing."""
from __future__ import annotations

from typing import Any


import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.ops.sparse_sequence import SparseSequenceLayout

from ..pooled_sparse_utils.document_layout import document_ranges
from ..pooled_sparse_utils.indexer import select_blocks, validate_budget, validate_chunk


class KPoolIndexer(nn.Module):
    """GLM-5.3 indexer: LayerNorm token K, gated pooling with APE, weighted heads."""

    def __init__(self, *, config: Any = None, module: nn.Module | None = None) -> None:
        """Construct an independent indexer or preserve HF parameter objects."""
        super().__init__()
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")
        config = module.config if module is not None else config
        self.config = config
        self.pool_size, self.token_budget = config.index_kpool, config.index_topk
        self.n_heads, self.head_dim = config.index_n_heads, config.index_head_dim
        validate_budget(self.pool_size, self.token_budget)
        if config.qk_rope_head_dim != 0 or not config.index_kpool_always_select_tail:
            raise ValueError("this GLM KPool reference requires NoPE and always-select-tail")
        if module is None:
            self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
            self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
            self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
            self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
            self.index_kpool_compress_ape = nn.Parameter(torch.zeros(self.pool_size, self.head_dim))
            self.index_kpool_compress_gate = nn.Parameter(torch.zeros(self.head_dim, config.hidden_size))
        else:
            for name in ("wq_b", "wk", "k_norm", "weights_proj", "index_kpool_compress_ape",
                         "index_kpool_compress_gate"):
                setattr(self, name, getattr(module, name))
            self.train(module.training)

    def project(
        self, hidden_states: torch.Tensor, q_resid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detach backbone activations; retain gradients for all indexer parameters."""
        if hidden_states.ndim != 3 or q_resid.ndim != 3 or hidden_states.shape[:2] != q_resid.shape[:2]:
            raise ValueError("KPool hidden states and Q latent must have matching [B,S,...] dimensions")
        hidden, latent = hidden_states.detach(), q_resid.detach()
        query = self.wq_b(latent).unflatten(-1, (self.n_heads, self.head_dim))
        key = self.k_norm(self.wk(hidden))
        # PyTorch exposes linear as a C binding; pylint infers a non-callable object.
        gates = F.linear(hidden, self.index_kpool_compress_gate)  # pylint: disable=not-callable
        weights = self.weights_proj(hidden).float() * self.n_heads ** -0.5
        return query, key, gates, weights

    def pool(self, key: torch.Tensor, gates: torch.Tensor,
        sequence_layout: SparseSequenceLayout | None = None) -> torch.Tensor:
        """Pool one document's complete blocks, preserving HF's BF16 rounding."""
        if sequence_layout is None:
            blocks = torch.arange(key.shape[0] // self.pool_size * self.pool_size,
                                  device=key.device).reshape(-1, self.pool_size)
        else:
            blocks = sequence_layout.pool_token_indices(self.pool_size, key.device)
        grouped, gates = key[blocks], gates[blocks]
        probabilities = (gates.float() + self.index_kpool_compress_ape.float()).softmax(1).to(key.dtype)
        return (probabilities * grouped).sum(1)

    @torch.no_grad()
    def forward(
        self, hidden_states: torch.Tensor, q_resid: torch.Tensor, *,
        actual_seq_len: tuple[int, ...] | None = None, query_chunk_size: int = 128,
    ) -> torch.Tensor:
        """Return document-local original-token routes [B,S,budget+p-1], no S*S mask."""
        validate_chunk(query_chunk_size)
        query, key, gates, weights = self.project(hidden_states, q_resid)
        batch, length = hidden_states.shape[:2]
        result = torch.full((batch, length, self.token_budget + self.pool_size - 1), -1,
                            device=hidden_states.device, dtype=torch.int32)
        for b, start, end in document_ranges(batch, length, actual_seq_len):
            pooled = self.pool(key[b, start:end], gates[b, start:end])
            route = select_blocks(query[b, start:end], pooled, weights[b, start:end],
                                  self.pool_size, self.token_budget, query_chunk_size)
            result[b, start:end] = torch.where(route >= 0, route + start, route)
        return result


def export_token_routes(indices: torch.Tensor, pool_size: int,
    sequence_layout: SparseSequenceLayout | None = None) -> torch.Tensor:
    """Expose HF-compatible original-token routes, including each query's forced tail."""
    offsets = torch.arange(pool_size, device=indices.device)
    tokens = indices.unsqueeze(-1) * pool_size + offsets
    tokens = tokens.masked_fill(indices.unsqueeze(-1) < 0, -1).flatten(-2)
    rows = (torch.arange(indices.shape[1], device=indices.device) if sequence_layout is None
            else sequence_layout.query_positions(indices.device)) + 1
    tail = rows[:, None] // pool_size * pool_size + offsets[:-1]
    tail = torch.where(tail < rows[:, None], tail, -1)
    return torch.cat((tokens, tail[None].expand(indices.shape[0], -1, -1)), -1).to(torch.int32)


def import_block_routes(routes: torch.Tensor, pool_size: int, token_budget: int,
    sequence_layout: SparseSequenceLayout | None = None) -> torch.Tensor:
    """Recover complete blocks from a previous full layer; the tail is generated by attention."""
    starts = routes[..., :token_budget:pool_size]
    positions = (torch.arange(routes.shape[1], device=routes.device) if sequence_layout is None
                 else sequence_layout.query_positions(routes.device))
    complete = (positions + 1) // pool_size
    blocks = starts // pool_size
    valid = (starts >= 0) & (starts % pool_size == 0) & (blocks < complete[None, :, None])
    return torch.where(valid, blocks, -1).to(torch.int32).contiguous()
