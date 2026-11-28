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
"""Qwen pooled sparse attention with shared eager/fused math and trainable indexing."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.ops import block_sparse_attention, rope
from hyper_parallel.components.ops.sparse_sequence import SparseSequenceLayout
from ..pooled_sparse_utils.document_layout import packed_lengths, document_ranges
from ..pooled_sparse_utils.indexer import (
    empty_attention_output, prepare_block_routes, validate_attention_inputs, validate_training_options,
)
from .indexer import QSAIndexer, QSAOffsetNorm
from .indexer_kl_loss import qsa_indexer_kl_loss


class QwenSparseAttentionModule(nn.Module):
    """Complete local QSA; kernel selection comes from the existing ops configuration."""

    def __init__(self, *, config: Any = None, module: nn.Module | None = None, layer_idx: int = 0,
                 indexer_loss_coeff: float = 0.0, query_chunk_size: int = 64) -> None:
        """Build local training math or adopt a compatible source without copying Parameters."""
        super().__init__()
        if (config is None) == (module is None):
            raise ValueError('provide exactly one of config or module')
        validate_training_options(indexer_loss_coeff, query_chunk_size)
        self.config = module.config if module is not None else config
        self.layer_idx = getattr(module, 'layer_idx', layer_idx)
        config = self.config
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = getattr(config, 'head_dim', config.hidden_size // self.num_heads)
        if min(self.num_heads, self.num_kv_heads, self.head_dim) < 1 or self.num_heads % self.num_kv_heads:
            raise ValueError('QSA requires positive dimensions and whole Q/KV groups')
        if getattr(config, 'attention_dropout', 0.0):
            raise ValueError('QSA currently requires attention_dropout=0')
        self.scaling = self.head_dim ** -0.5
        self.indexer_loss_coeff, self.query_chunk_size = float(indexer_loss_coeff), query_chunk_size
        loss = None
        if module is None:
            bias = getattr(config, 'attention_bias', False)
            self.q_proj = nn.Linear(config.hidden_size, 2 * self.num_heads * self.head_dim, bias=bias)
            self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
            self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)
            self.q_norm = QSAOffsetNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = QSAOffsetNorm(self.head_dim, config.rms_norm_eps)
            self.indexer = QSAIndexer(config=config)
            self.reset_parameters()
        else:
            for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'):
                setattr(self, name, getattr(module, name))
            self.indexer = QSAIndexer(module=module.indexer)
            self.scaling = module.scaling
            self.training = module.training
        expected = {'q_proj': (2*self.num_heads*self.head_dim, config.hidden_size),
                    'k_proj': (self.num_kv_heads*self.head_dim, config.hidden_size),
                    'v_proj': (self.num_kv_heads*self.head_dim, config.hidden_size),
                    'o_proj': (config.hidden_size, self.num_heads*self.head_dim)}
        if any(tuple(getattr(self, name).weight.shape) != shape for name, shape in expected.items()):
            raise ValueError('QSA source projections do not match the configured heads and gate')

    def reset_parameters(self) -> None:
        """Initialize new/meta-materialized parameters with Qwen offset-scale semantics."""
        for child in self.modules():
            if isinstance(child, nn.Linear):
                nn.init.normal_(child.weight, std=getattr(self.config, 'initializer_range', 0.02))
                if child.bias is not None:
                    nn.init.zeros_(child.bias)
        for norm in (self.q_norm, self.k_norm, self.indexer.q_layernorm, self.indexer.k_layernorm):
            nn.init.zeros_(norm.weight)

    @staticmethod
    def make_transforms() -> list:
        """Keep the source checkpoint's parameter names and representations."""
        return []

    def project_attention_inputs(self, hidden_states: torch.Tensor,
                                 position_embeddings: tuple[torch.Tensor, torch.Tensor]) -> tuple:
        """Prepare main Q/K/V and a single differentiable indexer projection."""
        batch, length, _ = hidden_states.shape
        cos, sin = position_embeddings
        if cos.shape != sin.shape or cos.ndim != 3 or cos.shape[:2] not in ((1, length), (batch, length)):
            raise ValueError('QSA cos/sin must have matching [B or 1,S,rotary_dim] shapes')
        positions = (cos.expand(batch, -1, -1), sin.expand(batch, -1, -1))
        query, gate = self.q_proj(hidden_states).reshape(batch, length, self.num_heads, 2*self.head_dim).chunk(2, -1)
        key = self.k_proj(hidden_states).reshape(batch, length, self.num_kv_heads, self.head_dim)
        query = rope(self.q_norm(query), positions[0].unsqueeze(2), positions[1].unsqueeze(2))
        key = rope(self.k_norm(key), positions[0].unsqueeze(2), positions[1].unsqueeze(2))
        value = self.v_proj(hidden_states).reshape(batch, length, self.num_kv_heads, self.head_dim)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.indexer_loss_coeff > 0):
            index_query, index_key = self.indexer.project(hidden_states, positions)
        return query, key, value, gate, index_query, index_key, positions

    def prepare_attention_inputs(self, hidden_states: torch.Tensor,
                                 position_embeddings: tuple[torch.Tensor, torch.Tensor],
                                 sequence_layout: SparseSequenceLayout | None = None) -> tuple:
        """Pool and select within the declared document boundaries."""
        query, key, value, gate, index_query, index_key, positions = self.project_attention_inputs(
            hidden_states, position_embeddings)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.indexer_loss_coeff > 0):
            pooled = torch.stack([self.indexer.pool(index_key[b], tuple(p[b] for p in positions), sequence_layout)
                                  for b in range(hidden_states.shape[0])])
            index = prepare_block_routes(index_query, pooled, None, self.indexer.pool_size,
                                         self.indexer.token_budget, self.query_chunk_size, sequence_layout)
        return query, key, value, gate, index

    def run_attention(
        self, inputs: tuple, loss_weight: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run sparse attention and connect the selected-block KL through the shared scaler."""
        query, key, value, _, index = inputs
        output, lse = block_sparse_attention(query, key, value, index.indices, block_size=self.indexer.pool_size,
                                             scale=self.scaling, query_chunk_size=self.query_chunk_size,
                                             sequence_layout=index.sequence_layout)
        loss = None
        if self.training and self.indexer_loss_coeff > 0 and torch.is_grad_enabled():
            loss = qsa_indexer_kl_loss(query, key, lse, index, pool_size=self.indexer.pool_size,
                                       scale=self.scaling, query_chunk_size=self.query_chunk_size)
            output = aux_loss_auto_scale(output, self.indexer_loss_coeff * loss_weight * loss)
        return output, loss

    def project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Apply the Qwen elementwise output gate, then the loaded output projection."""
        return self.o_proj((output * gate.sigmoid()).flatten(-2))

    def forward(self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None = None, cache: Any = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                document_lengths: tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Return (output, None); packed lengths isolate pooling, attention and KL per document."""
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            position_embeddings = tuple(p.unsqueeze(0) if p.ndim == 2 else p for p in position_embeddings)
        validate_attention_inputs(hidden_states, attention_mask, cache, kwargs)
        ends = packed_lengths(actual_seq_len, cu_seq_lens)
        if ends is None and document_lengths is None:
            inputs = self.prepare_attention_inputs(hidden_states, position_embeddings)
            attention_output, loss = self.run_attention(inputs)
            output = self.project_output(attention_output, inputs[3])
            self.indexer_loss = None if loss is None else loss.detach()
        else:
            output = self._forward_packed(hidden_states, position_embeddings, ends, document_lengths)
        return output.squeeze(0) if flattened else output, None

    def _forward_packed(self, hidden_states, position_embeddings, ends, document_lengths):
        batch, length = hidden_states.shape[:2]
        ranges = document_ranges(batch, length, ends, document_lengths)
        cos, sin = position_embeddings
        if cos.shape != sin.shape or cos.ndim != 3 or cos.shape[:2] not in ((1, length), (batch, length)):
            raise ValueError('QSA cos/sin must have matching [B or 1,S,rotary_dim] shapes')
        positions = (cos.expand(batch, -1, -1), sin.expand(batch, -1, -1))
        if not ranges:
            output = empty_attention_output(hidden_states, self)
            train_indexer = self.training and torch.is_grad_enabled() and self.indexer_loss_coeff > 0
            self.indexer_loss = output.new_zeros((), dtype=torch.float32) if train_indexer else None
            return output
        rows = torch.cat([torch.arange(b*length+start, b*length+end, device=hidden_states.device)
                          for b, start, end in ranges])
        lengths = tuple(end-start for _, start, end in ranges)
        layout = SparseSequenceLayout(lengths, lengths)
        compact = hidden_states.flatten(0, 1).index_select(0, rows).unsqueeze(0)
        compact_positions = tuple(p.flatten(0, 1).index_select(0, rows).unsqueeze(0) for p in positions)
        inputs = self.prepare_attention_inputs(compact, compact_positions, layout)
        attention_output, loss = self.run_attention(inputs)
        compact_output = self.project_output(attention_output, inputs[3]).squeeze(0)
        output = torch.zeros_like(hidden_states).flatten(0, 1).index_copy(0, rows, compact_output)
        self.indexer_loss = None if loss is None else loss.detach()
        return output.reshape_as(hidden_states)
