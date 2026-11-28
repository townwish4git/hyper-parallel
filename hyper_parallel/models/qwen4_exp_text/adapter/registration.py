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
"""Lazy architecture registration for sparse text training."""

import torch
from torch import nn

from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.components.modules.module_family import FamilyShardingContext, collect_family_modules
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_model_adapter


def register_materialization(model: nn.Module) -> None:
    """Restore deterministic RoPE state after meta initialization."""
    for module in model.modules():
        if type(module).__name__ != "Qwen4ExpTextRotaryEmbedding":
            continue
        with torch.device("cpu"):
            reference = type(module)(module.config)
        for name, value in reference.named_buffers(recurse=False):
            register_rebuildable_buffer(module, name, value=value, persistent=False)


def data_parallel_sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Own non-attention parameters replicated over CP; FSDP owns their gradient reduction."""
    if any(context.axis_sizes.get(axis, 1) != 1 for axis in ("tp", "ep", "pp")):
        raise ValueError("Pooled sparse training supports FSDP and CP, with TP=EP=PP=1")
    # Attention families own their complete parameter subtree. The root owns
    # embedding, decoder norms/MLP and LM head, without duplicating that claim.
    owned = {id(parameter) for boundary in collect_family_modules(model)
             if boundary.info.resolved.sharding is not None for parameter in boundary.module.parameters()}
    return {"": ModuleShardingSpec(
        params={name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned},
        in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False,
    )}


MODEL_SPEC = ModelAdapterSpec(
    sharding=data_parallel_sharding,
    architecture="Qwen4ExpForCausalLM",
    model_type="qwen4_exp_text",
    materialization=register_materialization,
)
register_model_adapter(MODEL_SPEC)
