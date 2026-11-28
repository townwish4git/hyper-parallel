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
"""kpool_sparse_attention owner-side selected-block KL objective."""
from __future__ import annotations

import torch

from hyper_parallel.components.ops import pooled_indexer_kl
from ..pooled_sparse_utils.indexer import PooledIndexerInputs
from ..pooled_sparse_utils.indexer_kl_loss import sparse_block_teacher


def kpool_indexer_kl_loss(query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                        index: PooledIndexerInputs, *, pool_size: int, scale: float,
                        query_chunk_size: int) -> torch.Tensor:
    """Return mean selected-block KL from GLM's absorbed Q and shared latent K.

    Keep the original QK attention scale after absorption; do not expand KV
    over heads. Only full-indexer layers call this objective. Shared layers
    reuse discrete routes without creating another indexer loss.
    """
    if index.key.shape[1] == 0:
        return sum(tensor.float().sum() * 0 for tensor in (index.query, index.key, index.weights))
    teacher = sparse_block_teacher(query, key, lse, index.indices, pool_size=pool_size,
                                   scale=scale, query_chunk_size=min(query_chunk_size, 16),
                                   sequence_layout=index.sequence_layout)
    loss = pooled_indexer_kl(index.query, index.key, index.weights, index.indices, teacher,
                            pool_size=pool_size, query_chunk_size=query_chunk_size,
                            sequence_layout=index.sequence_layout)
    count = (query.shape[0] * max(0, query.shape[1] - pool_size + 1) if index.sequence_layout is None
             else index.sequence_layout.valid_query_count(pool_size))
    return loss / max(count, 1)
