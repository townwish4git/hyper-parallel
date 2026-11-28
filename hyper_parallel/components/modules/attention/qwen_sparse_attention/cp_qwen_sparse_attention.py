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
"""QSA local-Q/global-KV AllGather baseline; mathematical projections stay local."""
from __future__ import annotations

from typing import Any

import torch

from ..pooled_sparse_utils.cp_layout import SparseCPPartition
from ..pooled_sparse_utils.document_layout import packed_lengths
from ..pooled_sparse_utils.indexer import empty_attention_output, prepare_block_routes, validate_attention_inputs
from .qwen_sparse_attention import QwenSparseAttentionModule


class CPQwenSparseAttentionModule(QwenSparseAttentionModule):
    """Equal contiguous source shards; global document metadata and local RoPE inputs."""

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the framework's CP communication domain."""
        if binding.cp_context is None:
            raise ValueError("QSA AG requires CPContext")
        self.cp_context = binding.cp_context

    def forward(self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None = None, cache: Any = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                document_lengths: tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Keep Q local and gather K/V plus raw index keys before document-wise pooling."""
        if not hasattr(self, 'cp_context'):
            raise RuntimeError("Bind QSA CP before forward")
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            position_embeddings = tuple(p.unsqueeze(0) if p.ndim == 2 else p for p in position_embeddings)
        validate_attention_inputs(hidden_states, attention_mask, cache, kwargs)
        ends = packed_lengths(actual_seq_len, cu_seq_lens)
        plan = SparseCPPartition.build(*hidden_states.shape[:2], self.cp_context, ends, document_lengths,
                                        self.indexer.pool_size, hidden_states.device)
        q, k, v, gate, iq, ik, positions = self.project_attention_inputs(plan.local_input(hidden_states),
                                                                        position_embeddings)
        k, v, ik = plan.gather_keys((k, v, ik), self.cp_context)
        # Indexer communication belongs to the KL graph only when that objective is enabled.
        index = None
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.indexer_loss_coeff > 0):
            global_positions = tuple(plan.gather_key(p, self.cp_context)[0] for p in positions)
            if plan.layout is not None:
                pooled = self.indexer.pool(ik[0], global_positions, plan.layout)[None]
                index = prepare_block_routes(plan.query(iq), pooled, None, self.indexer.pool_size,
                                             self.indexer.token_budget, self.query_chunk_size, plan.layout)
        if plan.layout is None:
            # Consume every gathered gradient edge even when this rank has no supervised/valid Q.
            output = empty_attention_output(hidden_states, self) + sum(t[..., :0].sum() for t in (k, v, ik))
            self.indexer_loss = output.new_zeros((), dtype=torch.float32)
        else:
            inputs = plan.query(q), k, v, plan.query(gate), index
            attention, loss = self.run_attention(inputs, plan.loss_weight(self.indexer.pool_size))
            output = plan.restore(self.project_output(attention, inputs[3]), hidden_states)
            self.indexer_loss = None if loss is None else loss.detach()*plan.loss_weight(self.indexer.pool_size)
        return output.squeeze(0) if flattened else output, None
