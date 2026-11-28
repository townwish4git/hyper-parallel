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
"""NoPE GLM KPool attention using original-token shared latent KV."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.modules.common.rms_norm import RMSNorm
from hyper_parallel.components.ops import block_sparse_mla
from hyper_parallel.components.ops.sparse_sequence import SparseSequenceLayout
from ..pooled_sparse_utils.document_layout import packed_lengths, document_ranges
from ..pooled_sparse_utils.indexer import (
    empty_attention_output, prepare_block_routes, validate_attention_inputs, validate_training_options, validate_budget,
)
from .indexer import KPoolIndexer, export_token_routes, import_block_routes
from .indexer_kl_loss import kpool_indexer_kl_loss


class KPoolSparseAttentionModule(nn.Module):
    """Complete local KPool MLA with differentiable K/V absorption and indexer KL."""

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
        self._configure_routing(config)
        self.num_heads, self.qk_head_dim = config.num_attention_heads, config.qk_nope_head_dim
        self.kv_lora_rank, self.v_head_dim = config.kv_lora_rank, config.v_head_dim
        if min(self.num_heads, self.qk_head_dim, self.kv_lora_rank, self.v_head_dim, config.q_lora_rank) < 1:
            raise ValueError('KPool attention dimensions must be positive')
        self.scaling = self.qk_head_dim ** -0.5
        self.indexer_loss_coeff, self.query_chunk_size = float(indexer_loss_coeff), query_chunk_size
        if module is None:
            bias = getattr(config, 'attention_bias', False)
            self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=bias)
            self.q_a_layernorm = RMSNorm(config=SimpleNamespace(hidden_size=config.q_lora_rank,
                                         eps=config.rms_norm_eps), cast_order='before_weight')
            self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads*self.qk_head_dim, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(config.hidden_size, self.kv_lora_rank, bias=bias)
            self.kv_a_layernorm = RMSNorm(config=SimpleNamespace(hidden_size=self.kv_lora_rank,
                                          eps=config.rms_norm_eps), cast_order='before_weight')
            self.kv_b_proj = nn.Linear(self.kv_lora_rank, self.num_heads*(self.qk_head_dim+self.v_head_dim), bias=False)
            self.o_proj = nn.Linear(self.num_heads*self.v_head_dim, config.hidden_size, bias=bias)
            self.indexer = None if self.skip_topk else KPoolIndexer(config=config)
            self.reset_parameters()
        else:
            if (module.indexer is None) != self.skip_topk or module.kv_b_proj.bias is not None:
                raise ValueError('KPool source indexer mode or bias-free KV up-projection does not match config')
            for name in ('q_a_proj', 'q_a_layernorm', 'q_b_proj', 'kv_a_proj_with_mqa',
                         'kv_a_layernorm', 'kv_b_proj', 'o_proj'):
                setattr(self, name, getattr(module, name))
            self.indexer = None if self.skip_topk else KPoolIndexer(module=module.indexer)
            self.scaling = module.scaling
            self.training = module.training
        expected = {'q_a_proj': (config.q_lora_rank, config.hidden_size),
                    'q_b_proj': (self.num_heads*self.qk_head_dim, config.q_lora_rank),
                    'kv_a_proj_with_mqa': (self.kv_lora_rank, config.hidden_size),
                    'kv_b_proj': (self.num_heads*(self.qk_head_dim+self.v_head_dim), self.kv_lora_rank),
                    'o_proj': (config.hidden_size, self.num_heads*self.v_head_dim)}
        if any(tuple(getattr(self, name).weight.shape) != shape for name, shape in expected.items()):
            raise ValueError('KPool source projections do not match the configured MLA dimensions')

    def _configure_routing(self, config):
        """Validate NoPE and assign full/shared routing before constructing projections."""
        if config.qk_rope_head_dim != 0 or getattr(config, 'attention_dropout', 0.0):
            raise ValueError('KPool attention requires NoPE and zero attention dropout')
        modes = getattr(config, 'indexer_types', None)
        if modes is not None and (not 0 <= self.layer_idx < len(modes)
                                  or any(m not in ('full', 'shared') for m in modes)):
            raise ValueError('indexer_types must specify full/shared for every layer')
        self.skip_topk = modes is not None and modes[self.layer_idx] == 'shared'
        if self.skip_topk and self.layer_idx == 0:
            raise ValueError('the first KPool layer must have a full indexer')
        self.next_skip_topk = (modes is not None and self.layer_idx+1 < len(modes)
                              and modes[self.layer_idx+1] == 'shared')
        self.pool_size, self.token_budget = config.index_kpool, config.index_topk
        validate_budget(self.pool_size, self.token_budget)
        if not config.index_kpool_always_select_tail:
            raise ValueError('KPool attention requires always-select-tail')

    def reset_parameters(self) -> None:
        """Initialize direct/meta builds while preserving GLM's scale and pooling conventions."""
        for child in self.modules():
            if isinstance(child, nn.Linear):
                nn.init.normal_(child.weight, std=getattr(self.config, 'initializer_range', 0.02))
                if child.bias is not None:
                    nn.init.zeros_(child.bias)
        for norm in (self.q_a_layernorm, self.kv_a_layernorm):
            nn.init.ones_(norm.weight)
        if self.indexer is not None:
            nn.init.ones_(self.indexer.k_norm.weight)
            nn.init.zeros_(self.indexer.k_norm.bias)
            nn.init.zeros_(self.indexer.index_kpool_compress_ape)
            nn.init.ones_(self.indexer.index_kpool_compress_gate)

    @staticmethod
    def make_transforms() -> list:
        """Retain the source's kv_b_proj Parameter rather than materializing absorbed weights."""
        return []

    def project_attention_inputs(self, hidden_states: torch.Tensor) -> tuple:
        """Absorb K into Q; the shared token KV bank is never expanded over heads."""
        batch, length, _ = hidden_states.shape
        latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(latent).reshape(batch, length, self.num_heads, self.qk_head_dim)
        weights = self.kv_b_proj.weight.reshape(self.num_heads, self.qk_head_dim+self.v_head_dim, self.kv_lora_rank)
        query = torch.einsum('bshd,hdc->bshc', query, weights[:, :self.qk_head_dim])
        bank = self.kv_a_layernorm(self.kv_a_proj_with_mqa(hidden_states)).unsqueeze(2)
        index = None
        if not self.skip_topk:
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.indexer_loss_coeff > 0):
                index = self.indexer.project(hidden_states, latent)
        return query, bank, index

    def prepare_attention_inputs(self, hidden_states: torch.Tensor,
                                 prev_topk_indices: torch.Tensor | None = None,
                                 sequence_layout: SparseSequenceLayout | None = None) -> tuple:
        """Pool full-layer keys or import discrete routes from the preceding layer."""
        query, bank, projected = self.project_attention_inputs(hidden_states)
        if self.skip_topk:
            indices = import_block_routes(prev_topk_indices, self.pool_size, self.token_budget, sequence_layout)
            return query, bank, indices
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.indexer_loss_coeff > 0):
            iq, ik, gates, iw = projected
            pooled = torch.stack([self.indexer.pool(ik[b], gates[b],
            sequence_layout) for b in range(hidden_states.shape[0])])
            index = prepare_block_routes(iq, pooled, iw, self.pool_size,
                                         self.token_budget, self.query_chunk_size, sequence_layout)
        return query, bank, index

    def run_attention(
        self, inputs: tuple, loss_weight: float = 1.0, sequence_layout: SparseSequenceLayout | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Shared layers reuse only discrete routes; full layers train their own indexer."""
        query, bank, index = inputs
        indices = index if self.skip_topk else index.indices
        output, lse = block_sparse_mla(query, bank, indices, block_size=self.pool_size,
                                       scale=self.scaling, query_chunk_size=self.query_chunk_size,
                                       sequence_layout=sequence_layout if self.skip_topk else index.sequence_layout)
        loss = None
        if not self.skip_topk and self.training and self.indexer_loss_coeff > 0 and torch.is_grad_enabled():
            loss = kpool_indexer_kl_loss(query, bank, lse, index, pool_size=self.pool_size,
                                       scale=self.scaling, query_chunk_size=self.query_chunk_size)
            output = aux_loss_auto_scale(output, self.indexer_loss_coeff * loss_weight * loss)
        return output, loss

    def project_output(self, output: torch.Tensor) -> torch.Tensor:
        """Restore per-head V only after attention, retaining kv_b_proj weight gradients."""
        weights = self.kv_b_proj.weight.reshape(self.num_heads, self.qk_head_dim+self.v_head_dim, self.kv_lora_rank)
        projected = torch.einsum('bshc,hvc->bshv', output, weights[:, self.qk_head_dim:])
        return self.o_proj(projected.flatten(-2))

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
                cache: Any = None, prev_topk_indices: torch.Tensor | None = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                document_lengths: tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Return output and optional HF token routes; shared routes retain their packed boundaries."""
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            if prev_topk_indices is not None and prev_topk_indices.ndim == 2:
                prev_topk_indices = prev_topk_indices.unsqueeze(0)
        validate_attention_inputs(hidden_states, attention_mask, cache, kwargs)
        ends = packed_lengths(actual_seq_len, cu_seq_lens)
        if self.skip_topk:
            expected = (*hidden_states.shape[:2], self.token_budget+self.pool_size-1)
            if prev_topk_indices is None or prev_topk_indices.shape != expected:
                raise ValueError('shared KPool layer requires matching previous token routes [B,S,budget+pool-1]')
            if (prev_topk_indices.device != hidden_states.device
                    or prev_topk_indices.dtype not in (torch.int32, torch.int64)):
                raise ValueError('previous token routes must be integers on the hidden-state device')
        if ends is None and document_lengths is None:
            output, routes, loss = self._forward_document(hidden_states, prev_topk_indices)
            self.indexer_loss = None if loss is None else loss.detach()
        else:
            output, routes = self._forward_packed(hidden_states, ends, prev_topk_indices, document_lengths)
        if flattened:
            output = output.squeeze(0)
            routes = None if routes is None else routes.squeeze(0)
        return output, None, routes

    def _forward_document(self, hidden_states, previous, loss_weight=1.0):
        inputs = self.prepare_attention_inputs(hidden_states, previous)
        attention_output, loss = self.run_attention(inputs, loss_weight)
        output = self.project_output(attention_output)
        routes = None
        if self.next_skip_topk:
            routes = previous if self.skip_topk else export_token_routes(inputs[2].indices, self.pool_size)
        return output, routes, loss

    def _forward_packed(self, hidden_states, ends, previous, document_lengths):
        batch, length = hidden_states.shape[:2]
        ranges = document_ranges(batch, length, ends, document_lengths)
        result = torch.zeros_like(hidden_states)
        routes = (torch.full((batch, length, self.token_budget+self.pool_size-1), -1,
                             device=hidden_states.device, dtype=torch.int32) if self.next_skip_topk else None)
        if not ranges:
            result = empty_attention_output(hidden_states, self)
            train_indexer = (not self.skip_topk and self.training and torch.is_grad_enabled()
                             and self.indexer_loss_coeff > 0)
            self.indexer_loss = result.new_zeros((), dtype=torch.float32) if train_indexer else None
            return result, routes
        rows = torch.cat([torch.arange(b*length+start, b*length+end, device=hidden_states.device)
                          for b, start, end in ranges])
        starts = torch.cat([torch.full((end-start,), start, device=hidden_states.device, dtype=torch.long)
                            for _, start, end in ranges])[None, :, None]
        lengths = tuple(end-start for _, start, end in ranges)
        layout = SparseSequenceLayout(lengths, lengths)
        compact = hidden_states.flatten(0, 1).index_select(0, rows).unsqueeze(0)
        local_routes = None
        if self.skip_topk:
            local_routes = previous.flatten(0, 1).index_select(0, rows).unsqueeze(0)
            local_routes = torch.where(local_routes >= starts, local_routes-starts, -1)
        inputs = self.prepare_attention_inputs(compact, local_routes, layout)
        attention_output, loss = self.run_attention(inputs, sequence_layout=layout)
        output = self.project_output(attention_output).squeeze(0)
        result = result.flatten(0, 1).index_copy(0, rows, output).reshape_as(hidden_states)
        if routes is not None:
            route = (local_routes if self.skip_topk
                     else export_token_routes(inputs[2].indices, self.pool_size, layout))
            route = torch.where(route >= 0, route+starts, -1).squeeze(0)
            routes = routes.flatten(0, 1).index_copy(0, rows, route.to(torch.int32)).reshape_as(routes)
        self.indexer_loss = None if loss is None else loss.detach()
        return result, routes
