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
"""Shared selected-block teacher and KL reference; each attention owns its training objective."""
from __future__ import annotations


import torch

from hyper_parallel.components.ops.sparse_sequence import SparseSequenceLayout


def block_indexer_kl(logits: torch.Tensor, teacher_mass: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-query KL over selectable complete blocks; teacher is stop-gradient.

    teacher_mass is the sum of MAIN-attention probabilities over original tokens
    in each block and over attention heads. Conditional normalization excludes the
    forced tail. This explicit research objective is not an official GLM/Qwen
    training recipe. The caller owns coefficient, valid-token reduction and scale.
    """
    if logits.shape != teacher_mass.shape or valid.shape != logits.shape or valid.dtype != torch.bool:
        raise ValueError("logits, teacher block mass and bool validity must have matching shapes")
    if logits.shape[-1] == 0:
        return logits.sum(-1) * 0
    target = teacher_mass.detach().float().masked_fill(~valid, 0)
    denominator = target.sum(-1, keepdim=True)
    target = target / denominator.clamp_min(torch.finfo(torch.float32).tiny)
    values = logits.float().masked_fill(~valid, float("-inf"))
    active = valid.any(-1, keepdim=True) & (denominator > 0)
    values = torch.where(active, values, torch.zeros_like(values))
    log_probs = values.log_softmax(-1).masked_fill(~valid, 0)
    terms = target * (target.clamp_min(torch.finfo(torch.float32).tiny).log() - log_probs)
    return terms.sum(-1)


@torch.no_grad()
def sparse_block_teacher(
    query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor, indices: torch.Tensor, *,
    pool_size: int, scale: float, query_chunk_size: int = 16, sequence_layout: SparseSequenceLayout | None = None,
) -> torch.Tensor:
    """Aggregate original-token sparse attention probabilities into selected blocks.

    Args:
        query: Main query [B,S,Hq,D], including its actual model Norm/RoPE.
        key: Original main key [B,S,Hkv,D], not the indexer's pooled key.
        lse: Detached main attention logsumexp [B,S,Hq], including the forced tail.
        indices: Complete block IDs [B,S,K] in the student's order; -1 is padding.
        pool_size: Original token count per complete block.
        scale: The main attention scale, unchanged by latent absorption.
        query_chunk_size: Bound on temporary selected-key materialization.

    Returns:
        Detached FP32 teacher [B,S,K], normalized over complete blocks after
        averaging heads. Rows without complete blocks are zero. The LSE must
        come from the identical routing, Q/K, scale, mask and implicit tail.
    """
    if query.ndim != 4 or key.ndim != 4 or (sequence_layout is None and query.shape[:2] != key.shape[:2]):
        raise ValueError("teacher Q/K must be BSHD with matching batch and sequence")
    batch, length, heads, dim = query.shape
    if heads % key.shape[2] or key.shape[-1] != dim or lse.shape != (batch, length, heads):
        raise ValueError("teacher head dimensions or LSE shape do not match main attention")
    if indices.ndim != 3 or indices.shape[:2] != (batch, length):
        raise ValueError("teacher complete block indices must have shape [B,S,K]")
    if sequence_layout is not None:
        sequence_layout.validate_shape(query, key)
    result = torch.zeros_like(indices, dtype=torch.float32)
    batches = torch.arange(batch, device=query.device)[:, None, None, None]
    offsets = torch.arange(pool_size, device=query.device)
    kv_heads, groups = key.shape[2], heads // key.shape[2]
    for start in range(0, length, query_chunk_size):
        end = min(start + query_chunk_size, length)
        ids = indices[:, start:end]
        positions = (torch.arange(start, end, device=query.device) if sequence_layout is None
                     else sequence_layout.query_positions(query.device)[start:end])
        complete = (positions + 1) // pool_size
        valid = (ids >= 0) & (ids < complete[None, :, None])
        token_ids = ids.clamp_min(0)[..., None] * pool_size + offsets
        if sequence_layout is not None:
            token_ids = token_ids + sequence_layout.query_key_starts(query.device)[None, start:end, None, None]
        selected = key[batches, token_ids.clamp_max(key.shape[1]-1).long()].float()
        q = query[:, start:end].float().reshape(batch, end-start, kv_heads, groups, dim)
        scores = torch.einsum("bqhgd,bqkphd->bqhgkp", q, selected) * scale
        normalizer = lse[:, start:end].float().reshape(batch, end-start, kv_heads, groups, 1, 1)
        log_prob = torch.where(valid[:, :, None, None, :, None], scores-normalizer,
                               torch.full_like(scores, float("-inf")))
        mass = log_prob.exp().sum(-1).mean((2, 3))
        result[:, start:end] = mass / mass.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    return result
