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
"""KPool local-Q/shared-latent-KV AllGather, including cross-layer route reuse."""
from __future__ import annotations

from typing import Any

import torch

from ..pooled_sparse_utils.cp_layout import SparseCPPartition
from ..pooled_sparse_utils.document_layout import packed_lengths
from ..pooled_sparse_utils.indexer import empty_attention_output, prepare_block_routes, validate_attention_inputs
from .indexer import export_token_routes, import_block_routes
from .kpool_sparse_attention import KPoolSparseAttentionModule


class CPKPoolSparseAttentionModule(KPoolSparseAttentionModule):
    """Gather the latent bank, never a head-expanded KV representation."""

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the existing CP context without creating process groups."""
        if binding.cp_context is None:
            raise ValueError("KPool AG requires CPContext")
        self.cp_context = binding.cp_context

    def forward(self, hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None, cache: Any = None,
                prev_topk_indices: torch.Tensor | None = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                document_lengths: tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Pool after AG so rank boundaries may split both full blocks and visible tails."""
        if not hasattr(self, 'cp_context'):
            raise RuntimeError("Bind KPool CP before forward")
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            if prev_topk_indices is not None and prev_topk_indices.ndim == 2:
                prev_topk_indices = prev_topk_indices.unsqueeze(0)
        validate_attention_inputs(hidden_states, attention_mask, cache, kwargs)
        ends = packed_lengths(actual_seq_len, cu_seq_lens)
        plan = SparseCPPartition.build(*hidden_states.shape[:2], self.cp_context, ends, document_lengths,
                                        self.pool_size, hidden_states.device)
        query, bank, projected = self.project_attention_inputs(plan.local_input(hidden_states))
        local_routes, gathered_index = None, []
        if self.skip_topk:
            bank, local_routes, index = self._gather_shared_inputs(bank, hidden_states, prev_topk_indices, plan)
        else:
            bank, gathered_index, index = self._gather_full_inputs(bank, projected, plan)
        routes = (torch.full((*hidden_states.shape[:2], self.token_budget+self.pool_size-1), -1,
                             device=hidden_states.device, dtype=torch.int32) if self.next_skip_topk else None)
        if plan.layout is None:
            zero = sum(t[..., :0].sum() for t in [bank, *gathered_index])
            output = empty_attention_output(hidden_states, self) + zero
            self.indexer_loss = output.new_zeros((), dtype=torch.float32) if not self.skip_topk else None
        else:
            inputs = plan.query(query), bank, index
            attention, loss = self.run_attention(inputs, plan.loss_weight(self.pool_size), plan.layout)
            output = plan.restore(self.project_output(attention), hidden_states)
            if routes is not None:
                selected = (local_routes if self.skip_topk
                            else export_token_routes(index.indices, self.pool_size, plan.layout))
                selected = torch.where(selected >= 0, selected+plan.document_starts[None, :, None], -1)
                routes = routes.flatten(0, 1).index_copy(
                    0, plan.query_rows, selected[0].to(torch.int32)).reshape_as(routes)
            self.indexer_loss = None if loss is None else loss.detach()*plan.loss_weight(self.pool_size)
        if flattened:
            output, routes = output.squeeze(0), None if routes is None else routes.squeeze(0)
        return output, None, routes

    def _gather_shared_inputs(self, bank, hidden_states, prev_topk_indices, plan):
        """Convert shared global token routes after gathering the source-owned bank."""
        bank = plan.gather_key(bank, self.cp_context)
        expected = (*hidden_states.shape[:2], self.token_budget+self.pool_size-1)
        if prev_topk_indices is None or prev_topk_indices.shape != expected:
            raise ValueError("shared KPool CP requires local query routes with global token IDs")
        local_routes = plan.query(prev_topk_indices)
        starts = plan.document_starts[None, :, None]
        local_routes = torch.where(local_routes >= starts, local_routes-starts, -1)
        index = None if plan.layout is None else import_block_routes(
            local_routes, self.pool_size, self.token_budget, plan.layout)
        return bank, local_routes, index

    def _gather_full_inputs(self, bank, projected, plan):
        """Keep main KV, indexer K and pool gates in one ordered collective."""
        iq, ik, gates, iw = projected
        bank, ik, gates = plan.gather_keys((bank, ik, gates), self.cp_context)
        index = None
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.indexer_loss_coeff > 0):
            gathered_index = [ik, gates]
            if plan.layout is not None:
                pooled = self.indexer.pool(ik[0], gates[0], plan.layout)[None]
                index = prepare_block_routes(plan.query(iq), pooled, plan.query(iw), self.pool_size,
                                             self.token_budget, self.query_chunk_size, plan.layout)
        return bank, gathered_index, index
