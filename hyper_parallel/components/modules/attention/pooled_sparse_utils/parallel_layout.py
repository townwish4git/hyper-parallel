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
"""Replicated sparse attention parameters with explicit external CP token ownership."""
from typing import Any

from torch import nn

from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary


def sparse_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """AG changes internal KV coverage; parameters and external local-Q ownership stay fixed."""
    del module_fqn, member
    placements = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(placements)
    if context.axis_sizes.get("cp", 1) > 1:
        tokens["cp"] = Shard(1)
    outputs = (("output", "attention_weights", "routes") if hasattr(module, "skip_topk")
               else ("output", "attention_weights"))
    return ModuleShardingSpec(params={name: dict(placements) for name, _ in module.named_parameters()},
                              in_src={"hidden_states": tokens}, in_dst={"hidden_states": dict(tokens)},
                              out_src={"output": dict(tokens)}, out_dst={"output": dict(tokens)},
                              out_names=outputs, is_boundary=True)


def validate_sparse_layout(*, module: nn.Module, sharding: Any, context: Any) -> None:
    """Reject layouts that would introduce unsupported TP inside the local sparse math."""
    if context.axis_sizes.get("tp", 1) != 1:
        raise ValueError("Pooled sparse attention currently requires TP=1")
    expected = sparse_sharding(module=module, module_fqn="", member=None, context=context)
    validate_tp_boundary(sharding, expected, name="pooled sparse attention")


def sparse_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Select local layout validation or binding to the framework-owned CPContext."""
    parallel = member.axis_sizes["cp"] > 1
    arguments = ("hidden_states",) if hasattr(module, "skip_topk") else ("hidden_states", "position_embeddings")
    return ParallelModuleSpec("attention.pooled_sparse", "cp" if parallel else "none",
                              {"forward": arguments} if parallel else {}, validate_sparse_layout)
