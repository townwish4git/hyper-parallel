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
"""Recipe-selected GLM context parallelism using HyperParallel transport."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import nn
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextLinearAttention

from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention import (
    KPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.layer_adapter import adopt_source_parameters
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.models.glm5_next.adapter.linear_attention import Glm5NextPackedKDA
from hyper_parallel.models.glm5_next.modeling_glm5_next import DecoderInput
from hyper_parallel.models.replacement import method_replacement, module_replacement


class Glm5NextCPKDA(Glm5NextPackedKDA):
    """Apply the same packed recurrence after an Ulysses head exchange."""

    def __init__(self, config: Glm5NextTextConfig, layer_idx: int, *, cp: CPContext) -> None:
        """Bind the CP mesh and determine the local head interval."""
        super().__init__(config, layer_idx)
        if self.num_heads % cp.size:
            raise ValueError("GLM KDA heads must divide evenly across the Ulysses CP group")
        self.cp = cp
        heads = self.num_heads // cp.size
        self.head_start = cp.rank * heads
        self.head_stop = self.head_start + heads

    def _run_recurrence(
        self, projected: tuple[torch.Tensor, ...], beta: torch.Tensor, offsets: tuple[int, ...],
    ) -> torch.Tensor:
        packed = self.cp.sequence_to_head(torch.cat((*projected, beta), dim=-1))
        *head_shards, head_beta = packed.split((self.head_dim,) * 4 + (1,), dim=-1)
        result = self._apply_recurrence(tuple(head_shards), head_beta, offsets, self.head_start, self.head_stop)
        return self.cp.head_to_sequence(result)


@module_replacement
def replace_kda(*, module: nn.Module, module_fqn: str, context: Mapping[str, Any]) -> nn.Module:
    """Select single-device or CP KDA while keeping the source parameters.

    Args:
        module: Transformers GLM linear attention to replace.
        module_fqn: Qualified name of the source layer.
        context: Build context containing the model configs and parallel mesh.
    """
    if not isinstance(module, Glm5NextTextLinearAttention):
        raise TypeError(f"Expected GLM KDA at {module_fqn!r}, got {type(module).__name__}")
    mesh = context.get("mesh")
    cp = CPContext(mesh.cp_mesh) if mesh is not None and mesh.cp_size > 1 else None
    config = next(config for config in context["module_configs"] if isinstance(config, Glm5NextTextConfig))
    with torch.device("meta"):
        replacement = (Glm5NextPackedKDA(config, module.layer_idx) if cp is None
                       else Glm5NextCPKDA(config, module.layer_idx, cp=cp))
    adopt_source_parameters(replacement, module, tuple(name for name, _ in module.named_children()))
    return replacement


@method_replacement
def replace_packed_attention_inputs(
    *, module: nn.Module, method_fqn: str, original_method: Callable, context: Mapping[str, Any],
) -> Callable:
    """Enable mixed packed attention after the recipe has selected each module.

    Args:
        module: GLM text decoder with the MTP layer at the tail.
        method_fqn: Qualified name of the packed attention input method.
        original_method: Transformers per-document fallback method.
        context: The model replacement build context.
    """
    del original_method, context
    if any(not isinstance(layer.self_attn, (Glm5NextPackedKDA, KPoolSparseAttentionModule))
           for layer in module.layers) or not isinstance(module.layers[-1].self_attn, KPoolSparseAttentionModule):
        raise ValueError(f"{method_fqn} requires packed KDA and KPool replacements, including MTP")

    def packed_attention_inputs(layout: DecoderInput) -> dict[str, tuple[int, ...]]:
        return {"cu_seq_lens": layout.offsets, "document_lengths": layout.document_lengths}

    return packed_attention_inputs


@method_replacement
def replace_training_inputs(
    *, module: nn.Module, method_fqn: str, original_method: Callable, context: Mapping[str, Any],
) -> Callable:
    """Gather the pre-fusion token row and return each CP rank's query interval.

    Args:
        module: Model exposing the input preparation method.
        method_fqn: Fully qualified name of the selected method.
        original_method: Single-device input preparation callable.
        context: Recipe build context containing the job mesh.
    """
    del module, method_fqn
    mesh = context.get("mesh")
    if mesh is None or mesh.cp_size == 1:
        return original_method
    cp = CPContext(mesh.cp_mesh)

    def prepare_training_inputs(
        input_ids: torch.Tensor, attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, int, int]:
        """Gather the token and mask fields and retain the local query coordinates.

        Args:
            input_ids: Rank-local token IDs before modality fusion.
            attention_mask: Optional rank-local validity mask.
        """
        fields = input_ids if attention_mask is None else torch.cat((input_ids, attention_mask.to(input_ids)), dim=0)
        gathered, partition = cp.gather_sequence(fields)
        global_mask = gathered[1:].bool() if attention_mask is not None else None
        start = partition.offset
        return gathered[:1], global_mask, start, start + input_ids.shape[1]

    return prepare_training_inputs
