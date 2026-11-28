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
"""Translate packed text metadata for pooled sparse attention families."""

from collections.abc import Mapping
from typing import Any

import torch

from hyper_parallel.components.modules.attention.pooled_sparse_utils.document_layout import (
    document_ranges, packed_lengths,
)
from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter, RuntimeInputContext


class PooledSparseRuntime(RuntimeInputAdapter):
    """Forward host document boundaries; TextParallelBatch owns positions and labels.

    CP keeps global document boundaries while TextParallelBatch shards tokens.
    Head parallelism is not implemented for these sparse attention families.
    """

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare model-only packed metadata."""
        return ("actual_seq_len",)

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> Mapping[str, Any]:
        """Validate physical document coverage once per microbatch."""
        if context.options.get("attention_mode") != "compressed":
            raise ValueError("PooledSparseRuntime requires attention_mode='compressed'")
        if context.parallel_sizes["tp"] != 1:
            raise ValueError("Pooled sparse model integration currently requires TP=1")
        if len(context.local_input_shape) != 2:
            raise ValueError("Pooled sparse training expects input_ids with shape [B,S]")
        boundaries = batch.get("cu_seq_lens")
        # TextParallelBatch may transport metadata to the accelerator. Convert
        # once per microbatch, never inside each attention layer or replay.
        if isinstance(boundaries, torch.Tensor):
            boundaries = boundaries.cpu()
        lengths = packed_lengths(None, boundaries)
        if lengths is None:
            raise ValueError("Pooled sparse training requires host cu_seq_lens")
        batch_size, local_length = context.local_input_shape
        document_ranges(batch_size, local_length * context.parallel_sizes["cp"], lengths)
        return {"actual_seq_len": lengths}
