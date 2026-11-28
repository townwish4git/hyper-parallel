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
"""Shared pooled-indexer operands, routing and local execution validation."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any


import torch

from hyper_parallel.components.ops.sparse_sequence import SparseSequenceLayout

from hyper_parallel.components.ops import pooled_indexer


@dataclass
class PooledIndexerInputs:
    """Differentiable index operands and detached complete-block IDs."""

    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    indices: torch.Tensor
    sequence_layout: SparseSequenceLayout | None = None


def block_scores(
    query: torch.Tensor, pooled_key: torch.Tensor, weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score [Q,H,D] against [N,D], keeping the indexer graph differentiable."""
    scores = torch.einsum("qhd,nd->qhn", query.float(), pooled_key.float())
    scores = (scores * query.shape[-1] ** -0.5).relu()
    if weights is not None:
        scores = scores * weights.float().unsqueeze(-1)
    return scores.sum(dim=1)


def select_blocks(
    query: torch.Tensor, pooled_key: torch.Tensor, weights: torch.Tensor | None,
    pool_size: int, token_budget: int, query_chunk_size: int,
) -> torch.Tensor:
    """Dispatch causal block selection; KL trains the separately projected inputs."""
    return pooled_indexer(query, pooled_key, weights, pool_size=pool_size,
                          token_budget=token_budget, query_chunk_size=query_chunk_size)


def validate_budget(pool_size: int, token_budget: int) -> None:
    """Require whole positive pools within the token budget."""
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (pool_size, token_budget)):
        raise ValueError("pool size and token budget must be positive integers")
    if token_budget % pool_size:
        raise ValueError("token budget must be divisible by pool size")


def validate_chunk(chunk_size: int) -> None:
    """Require a positive query chunk length."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("query_chunk_size must be a positive integer")


def prepare_block_routes(query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor | None,
                         pool_size: int, token_budget: int, query_chunk_size: int,
                         sequence_layout: SparseSequenceLayout | None = None) -> PooledIndexerInputs:
    """Select once without detaching the operands subsequently consumed by KL."""
    with torch.no_grad():
        if sequence_layout is not None:
            routes = pooled_indexer(query[0], key[0], None if weights is None else weights[0],
                                     pool_size=pool_size, token_budget=token_budget,
                                     query_chunk_size=query_chunk_size, sequence_layout=sequence_layout)
            routes = routes[None, :, :token_budget:pool_size]
        else:
            routes = torch.stack([
                select_blocks(query[b], key[b], None if weights is None else weights[b],
                              pool_size, token_budget, query_chunk_size)[:, :token_budget:pool_size]
                for b in range(query.shape[0])
            ])
        indices = torch.where(routes >= 0, routes // pool_size, -1).contiguous()
    if weights is None:
        weights = torch.ones(query.shape[:-1], device=query.device, dtype=torch.float32)
    return PooledIndexerInputs(query, key, weights, indices, sequence_layout)


def validate_sparse_family(*, config: Any, module: Any, context: Any, member: Any) -> None:
    """Reject unimplemented parallel execution before allocating any parameters."""
    del config, module, context
    if member.axis_sizes['tp'] != 1:
        raise ValueError('Pooled sparse attention currently requires TP=1')


def validate_training_options(loss_coeff: float, query_chunk_size: int) -> None:
    """Check scalar options independently of the selected kernel implementation."""
    if isinstance(loss_coeff, bool) or not isinstance(loss_coeff, (int, float)):
        raise TypeError('indexer_loss_coeff must be a real scalar')
    if not isfinite(loss_coeff) or loss_coeff < 0:
        raise ValueError('indexer_loss_coeff must be finite and nonnegative')
    validate_chunk(query_chunk_size)


def validate_attention_inputs(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None,
                              cache: Any, kwargs: dict[str, Any]) -> None:
    """Require host document metadata instead of custom masks or cached decoding."""
    if hidden_states.ndim != 3 or min(hidden_states.shape) < 1:
        raise ValueError('hidden_states must be nonempty [B,S,H]')
    if attention_mask is not None or cache is not None or kwargs.get("use_cache", False):
        raise ValueError('Use host document_lengths for padding; custom mask or KV cache is unsupported')
    unsupported = {key for key, value in kwargs.items() if value is not None
                   and key not in ('position_ids', 'input_ids', 'use_cache',
                                   'output_attentions', 'output_router_logits')}
    if unsupported or kwargs.get('output_attentions', False):
        raise ValueError(f'Unsupported pooled attention options: {sorted(unsupported)}; attention weights unavailable')


def empty_attention_output(hidden_states: torch.Tensor, module: torch.nn.Module) -> torch.Tensor:
    """Keep finite zero gradients when every physical document is padding.

    Empty slices avoid reading padding values or reducing entire parameters.
    The parameter edges keep an all-padding microbatch usable with distributed
    gradient accumulation later, without invoking attention on an empty input.
    """
    zero = hidden_states[..., :0].sum()
    for parameter in module.parameters():
        if parameter.requires_grad:
            zero = zero + parameter.reshape(-1)[:0].sum().to(hidden_states.dtype)
    return torch.zeros_like(hidden_states) + zero
