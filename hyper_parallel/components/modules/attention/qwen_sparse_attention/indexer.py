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

from hyper_parallel.components.ops.sparse_sequence import SparseSequenceLayout

from hyper_parallel.components.ops import rms_norm_fp32_affine, rope

from ..pooled_sparse_utils.document_layout import document_ranges
from ..pooled_sparse_utils.indexer import select_blocks, validate_budget, validate_chunk


class QSAOffsetNorm(nn.Module):
    """Qwen's 1+weight scale, multiplied in FP32 before the dtype cast."""

    def __init__(self, width: int, eps: float) -> None:
        """Own the source offset scale, initially zero."""
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize and multiply the offset scale before restoring the input dtype."""
        return rms_norm_fp32_affine(x, 1 + self.weight.float(), self.eps)


class QSAIndexer(nn.Module):
    """Qwen QSA: mean raw K, then RMSNorm and block-start partial RoPE."""

    def __init__(self, *, config: Any = None, module: nn.Module | None = None) -> None:
        """Construct an independent indexer or preserve HF parameter objects."""
        super().__init__()
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")
        if module is not None:
            if isinstance(module, QSAIndexer):
                self.n_heads, self.head_dim = module.n_heads, module.head_dim
                self.pool_size, self.token_budget = module.pool_size, module.token_budget
                kv_heads = 1
            else:
                self.n_heads, self.head_dim = module.index_n_heads, module.index_head_dim
                self.pool_size, self.token_budget = module.compress_ratio, module.token_budget
                kv_heads = module.index_kv_heads
            self.index_qk_proj = module.index_qk_proj
            self.q_layernorm, self.k_layernorm = module.q_layernorm, module.k_layernorm
            self.training = module.training
        else:
            self.n_heads, self.head_dim = config.indexer_n_heads, config.indexer_head_dim
            self.pool_size, self.token_budget = config.indexer_compress_ratio, config.indexer_budget
            kv_heads = config.indexer_kv_heads
            self.index_qk_proj = nn.Linear(config.hidden_size, (self.n_heads + 1) * self.head_dim, bias=False)
            self.q_layernorm = QSAOffsetNorm(self.head_dim, config.rms_norm_eps)
            self.k_layernorm = QSAOffsetNorm(self.head_dim, config.rms_norm_eps)
        if kv_heads != 1:
            raise ValueError("QSA indexer requires one index KV head")
        validate_budget(self.pool_size, self.token_budget)

    def project(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce differentiable index Q and raw K from detached backbone states."""
        if hidden_states.ndim != 3:
            raise ValueError("QSA hidden states must have shape [B,S,H]")
        qk = self.index_qk_proj(hidden_states.detach())
        query, key = qk.split((self.n_heads * self.head_dim, self.head_dim), dim=-1)
        query = self.q_layernorm(query.unflatten(-1, (self.n_heads, self.head_dim)))
        cos, sin = position_embeddings
        return rope(query, cos.unsqueeze(-2), sin.unsqueeze(-2)), key

    def pool(
        self, key: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
        sequence_layout: SparseSequenceLayout | None = None,
    ) -> torch.Tensor:
        """Pool complete document blocks; rotate at the FIRST token's position."""
        if sequence_layout is None:
            blocks = torch.arange(key.shape[0] // self.pool_size * self.pool_size,
                                  device=key.device).reshape(-1, self.pool_size)
        else:
            blocks = sequence_layout.pool_token_indices(self.pool_size, key.device)
        count = blocks.shape[0]
        pooled = key[blocks].float().mean(1)
        pooled = self.k_layernorm(pooled.to(key.dtype))
        if count == 0:
            return pooled
        cos, sin = position_embeddings
        # A block key has one head. Keep that axis for the common fused RoPE ABI.
        block_cos = cos[blocks[:, 0]].unsqueeze(1)
        block_sin = sin[blocks[:, 0]].unsqueeze(1)
        return rope(pooled.unsqueeze(1), block_cos, block_sin).squeeze(1)

    @torch.no_grad()
    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor], *,
        actual_seq_len: tuple[int, ...] | None = None, query_chunk_size: int = 128,
    ) -> torch.Tensor:
        """Select original-token routes without materializing the main attention mask."""
        validate_chunk(query_chunk_size)
        cos, sin = position_embeddings
        batch, length = hidden_states.shape[:2]
        if cos.ndim != 3 or cos.shape[:2] != (batch, length) or sin.shape != cos.shape:
            raise ValueError("QSA position embeddings must have shape [B,S,rotary_dim]")
        query, key = self.project(hidden_states, position_embeddings)
        result = torch.full((batch, length, self.token_budget + self.pool_size - 1), -1,
                            device=hidden_states.device, dtype=torch.int32)
        for b, start, end in document_ranges(batch, length, actual_seq_len):
            pooled = self.pool(key[b, start:end], (cos[b, start:end], sin[b, start:end]))
            route = select_blocks(query[b, start:end], pooled, None,
                                  self.pool_size, self.token_budget, query_chunk_size)
            result[b, start:end] = torch.where(route >= 0, route + start, route)
        return result
