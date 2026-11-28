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
"""AG routing between physical token shards and compact document-local operands."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.components.ops.sparse_sequence import SparseSequenceLayout
from .document_layout import document_ranges


@dataclass
class SparseCPPartition:
    """Local query rows and causal prefixes selected from an AllGather KV bank."""

    layout: SparseSequenceLayout | None
    query_rows: torch.Tensor
    key_rows: torch.Tensor
    document_starts: torch.Tensor
    global_valid_queries: int

    @classmethod
    def build(cls, batch: int, local_length: int, context: Any, ends: tuple[int, ...] | None,
              valid_lengths: tuple[int, ...] | None, pool_size: int, device: torch.device) -> SparseCPPartition:
        """Interpret metadata in global per-batch coordinates, never local pool coordinates."""
        global_length = local_length * context.size
        documents = document_ranges(batch, global_length, ends, valid_lengths)
        begin, stop = context.rank*local_length, (context.rank+1)*local_length
        q_rows, k_rows, starts, q_lengths, k_lengths = [], [], [], [], []
        for b, start, end in documents:
            left, right = max(start, begin), min(end, stop)
            if left >= right:
                continue
            q_rows.extend(range(b*local_length+left-begin, b*local_length+right-begin))
            k_rows.extend(range(b*global_length+start, b*global_length+right))
            starts.extend([start]*(right-left))
            q_lengths.append(right-left)
            k_lengths.append(right-start)
        layout = SparseSequenceLayout(tuple(q_lengths), tuple(k_lengths)) if q_lengths else None
        tensors = [torch.tensor(values, dtype=torch.long, device=device) for values in (q_rows, k_rows, starts)]
        count = sum(max(0, end-start-pool_size+1) for _, start, end in documents)
        return cls(layout, *tensors, count)

    def local_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Exclude padding values before projection; zero ranks still participate in AG."""
        if self.layout is None:
            # Empty NPU index_copy is not a reliable zero-initialization operation.
            # Keep an empty input edge without reading padding or launching that copy.
            return torch.zeros_like(hidden_states) + hidden_states[..., :0].sum()
        flat = hidden_states.flatten(0, 1)
        clean = torch.zeros_like(flat).index_copy(0, self.query_rows, flat.index_select(0, self.query_rows))
        return clean.reshape_as(hidden_states)

    def query(self, tensor: torch.Tensor) -> torch.Tensor:
        """Compact only this rank's valid query tokens."""
        return tensor.flatten(0, 1).index_select(0, self.query_rows).unsqueeze(0)

    def gather_key(self, tensor: torch.Tensor, context: Any) -> torch.Tensor:
        """Gather source-owned KV then select relevant causal prefixes; backward sums consumers."""
        gathered, _ = context.gather_sequence(tensor, dim=1)
        return gathered.flatten(0, 1).index_select(0, self.key_rows).unsqueeze(0)

    def gather_keys(self, tensors: tuple[torch.Tensor, ...], context: Any) -> tuple[torch.Tensor, ...]:
        """Use one differentiable payload so all ranks share one backward collective order."""
        shapes = [tensor.shape[2:] for tensor in tensors]
        flat = [tensor.flatten(2) for tensor in tensors]
        payload = self.gather_key(torch.cat(flat, dim=-1), context)
        pieces = payload.split([tensor.shape[-1] for tensor in flat], dim=-1)
        return tuple(piece.reshape(*payload.shape[:2], *shape) for piece, shape in zip(pieces, shapes))

    def restore(self, compact: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Restore physical local rows, including zeros for padding."""
        return torch.zeros_like(reference).flatten(0, 1).index_copy(
            0, self.query_rows, compact.squeeze(0)).reshape_as(reference)

    def loss_weight(self, pool_size: int) -> float:
        """Each CP shard contributes its valid query share of one global KL objective."""
        count = 0 if self.layout is None else self.layout.valid_query_count(pool_size)
        return count / max(1, self.global_valid_queries)
