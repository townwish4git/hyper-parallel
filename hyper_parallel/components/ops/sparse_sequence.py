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
"""Document-local routing for packed queries and causal KV prefixes."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch


@dataclass(frozen=True)
class SparseSequenceLayout:
    """Compact documents; each query interval ends at its KV prefix's last token.

    Tensors use [1, total_tokens, ...] before the kernel's TND view. Block and
    token IDs remain document-local. A CP rank supplies its local query interval
    and the KV prefix ending at that interval, so right-aligned causality gives
    the actual document offset. Padding and documents with no local queries are
    removed before constructing this layout.
    """

    query_lengths: tuple[int, ...]
    key_lengths: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.query_lengths or len(self.query_lengths) != len(self.key_lengths):
            raise ValueError("sparse layout requires matching nonempty query/key document lengths")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1
               for x in self.query_lengths + self.key_lengths):
            raise ValueError("compact sparse document lengths must be positive integers")
        if any(q > k for q, k in zip(self.query_lengths, self.key_lengths)):
            raise ValueError("each causal KV prefix must cover its query interval")

    @property
    def query_offsets(self) -> tuple[int, ...]:
        """First local query's position within each original document."""
        return tuple(k-q for q, k in zip(self.query_lengths, self.key_lengths))

    @property
    def query_starts(self) -> tuple[int, ...]:
        """Host cumulative query boundaries, including both endpoints."""
        return (0, *accumulate(self.query_lengths))

    @property
    def key_starts(self) -> tuple[int, ...]:
        """Host cumulative KV boundaries, including both endpoints."""
        return (0, *accumulate(self.key_lengths))

    def validate_shape(self, query: torch.Tensor, key: torch.Tensor) -> None:
        """Reject a mismatched compact bank before entering a fused kernel."""
        if query.shape[:2] != (1, sum(self.query_lengths)) or key.shape[:2] != (1, sum(self.key_lengths)):
            raise ValueError("compact sparse Q/K tensors do not match document lengths")

    def query_positions(self, device: torch.device | str) -> torch.Tensor:
        """Device document-local positions; no device-to-host length reads."""
        return torch.cat([torch.arange(offset, offset+length, device=device)
                          for length, offset in zip(self.query_lengths, self.query_offsets)])

    def query_key_starts(self, device: torch.device | str, pool_size: int = 1) -> torch.Tensor:
        """Start of each query's document in the concatenated original/pooled bank."""
        starts = (0, *accumulate(k // pool_size for k in self.key_lengths))
        return torch.cat([torch.full((q,), start, dtype=torch.long, device=device)
                          for q, start in zip(self.query_lengths, starts)])

    def pool_token_indices(self, pool_size: int, device: torch.device | str) -> torch.Tensor:
        """Gather complete pools without allowing a block to cross a document boundary."""
        starts = [torch.arange(k // pool_size, device=device) * pool_size + start
                  for k, start in zip(self.key_lengths, self.key_starts)]
        return torch.cat(starts)[:, None] + torch.arange(pool_size, device=device)

    def valid_query_count(self, pool_size: int) -> int:
        """Number of local queries with at least one visible complete pool."""
        return sum(max(0, q-max(0, pool_size-1-offset))
                   for q, offset in zip(self.query_lengths, self.query_offsets))

    def cumulative(self, device: torch.device | str, dtype: torch.dtype = torch.int64,
                   pool_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Kernel boundaries including zero; PoolKeyIndexer explicitly drops that zero."""
        keys = (0, *accumulate(k // pool_size for k in self.key_lengths))
        return (torch.tensor(self.query_starts, device=device, dtype=dtype),
                torch.tensor(keys, device=device, dtype=dtype))

    def padded_query_indices(self, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Map compact rows to the backward QSAG ABI [document, max_query_length]."""
        width = max(self.query_lengths)
        rows = torch.arange(width, device=device)
        lengths = torch.tensor(self.query_lengths, device=device)
        starts = torch.tensor(self.query_starts[:-1], device=device)
        return (starts[:, None] + rows).clamp_max(sum(self.query_lengths)-1), rows < lengths[:, None]
