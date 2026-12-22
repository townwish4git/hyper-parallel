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
"""Lazy registration and training contracts for the multimodal model."""

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.module_family import (
    FamilyShardingContext,
    collect_family_modules,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.module_binding import (
    NativeParallelBindingRequest,
    ParallelModuleSpec,
)
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.registry import register_custom_model, register_model_adapter

from .sequence import sequence_context


def sequence_layout(*, module: Any, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Keep weights replicated and describe contiguous sequence ownership.

    Args:
        module: Module whose execution or layout is being configured.
        module_fqn: Module fqn used by this operation.
        member: Member used by this operation.
        context: Model construction or numerical-validation context.
    """
    del member
    replicated = {axis: Replicate() for axis in context.axis_sizes if axis in ("tp", "cp")}
    local = dict(replicated)
    if context.axis_sizes["cp"] > 1 and not module_fqn.startswith("model.visual."):
        local["cp"] = Shard(1)
    params = {name: dict(replicated) for name, _ in module.named_parameters()}
    inputs = {"hidden_states": local}
    outputs = {"output": local}
    return ModuleShardingSpec(
        params=params,
        in_src=inputs,
        in_dst=inputs,
        out_src=outputs,
        out_dst=outputs,
        out_names=["output", "attention_weights"] if hasattr(module, "indexer") else None,
    )


def validate_sequence_layout(*, module: Any, sharding: ModuleShardingSpec, context: Any) -> None:
    """Reject parameter sharding that the gather-based component does not implement.

    Args:
        module: Module whose execution or layout is being configured.
        sharding: Declared parameter and activation layouts.
        context: Model construction or numerical-validation context.
    """
    del module, context
    for axes in sharding.params.values():
        if any(not isinstance(placement, Replicate) for placement in axes.values()):
            raise ValueError("Qwen4 QSA, PLE and vision attention require replicated parameters")


def native_parallel(*, model: Any, context: Any) -> tuple[NativeParallelBindingRequest, ...]:
    """Declare existing class forwards to the planner without injecting computation.

    Args:
        model: Final constructed training model.
        context: Model construction or numerical-validation context.
    """
    requests = []
    for name, module in model.named_modules():
        if name.endswith((".self_attn", ".ple")):
            kind = "cp" if context.axis_sizes["cp"] > 1 else "none"
            protocol = ParallelModuleSpec(
                "qwen4.sequence_history",
                kind,
                {"gather_history": ("hidden_states",)},
                validate=validate_sequence_layout,
            )
        elif name.startswith("model.visual.blocks.") and name.endswith(".attn"):
            protocol = ParallelModuleSpec("qwen4.replicated_vision", validate=validate_sequence_layout)
        else:
            continue
        requests.append(NativeParallelBindingRequest((name,), protocol, sequence_layout))
    return tuple(requests)


def _materialization(model: nn.Module) -> None:
    """Restore deterministic rotary buffers without touching persistent n-gram state."""
    # Registry construction attaches the mesh after the HF constructor returns.
    text = model.model.language_model
    if hasattr(text, "cp") and text.cp is None:
        text.cp = sequence_context(getattr(model, "_hp_module_build_context", None))
        if hasattr(model, "mtp"):
            model.mtp.cp = text.cp
    for module in model.modules():
        if type(module).__name__ in ("Qwen4ExpTextRotaryEmbedding", "Qwen4ExpVisionRotaryEmbedding"):
            with torch.device("cpu"):
                reference = type(module)(module.config)
            for name, value in reference.named_buffers(recurse=False):
                register_rebuildable_buffer(module, name, value=value, persistent=False)


def _sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Keep all parameters outside expert, attention and PLE boundaries replicated on CP."""
    if any(context.axis_sizes.get(axis, 1) > 1 for axis in ("tp", "pp")):
        raise ValueError("Qwen4 Exp training requires TP=PP=1")
    owned = {id(parameter) for entry in collect_family_modules(model)
             if entry.info.resolved.sharding is not None for parameter in entry.module.parameters()}
    for request in native_parallel(model=model, context=context):
        for name in request.match:
            owned.update(id(parameter) for parameter in model.get_submodule(name).parameters())
    params = {name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned}
    return {"": ModuleShardingSpec(params=params, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False)}


MODEL_SPEC = ModelAdapterSpec(
    architecture="Qwen4ExpForConditionalGeneration",
    model_type="qwen4_exp",
    native_parallel=native_parallel,
    sharding=_sharding,
    materialization=_materialization,
)
register_model_adapter(MODEL_SPEC)
register_custom_model(MODEL_SPEC.architecture, "hyper_parallel.models.qwen4_exp.modeling_qwen4_exp",
                      MODEL_SPEC.architecture)

__all__ = ["MODEL_SPEC"]
