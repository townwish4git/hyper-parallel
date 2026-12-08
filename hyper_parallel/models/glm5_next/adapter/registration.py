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
"""Register model-owned integration providers."""

from typing import Any

from torch import nn

from hyper_parallel.components.modules.module_family import collect_family_modules
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.glm5_next.adapter import TRAINING_ARCHITECTURE
from hyper_parallel.models.registry import register_custom_model, register_model_adapter


def _sharding(*, model: nn.Module, context: Any) -> dict[str, ModuleShardingSpec]:
    """Own replicated GLM parameters outside module-family sharding boundaries."""
    del context
    owned = {id(parameter) for boundary in collect_family_modules(model)
             if boundary.info.resolved.sharding is not None for parameter in boundary.module.parameters()}
    return {"": ModuleShardingSpec(
        params={name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned},
        in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False,
    )}


def _load_validation():
    """Load validation-only declarations lazily."""
    from .validation import get_validation_spec  # pylint: disable=C0415

    return get_validation_spec()


def _load_encoder_parallel():
    """Load vision boundaries and the Encoder-DP/CP bridge lazily."""
    from .distributed.encoder_parallel import get_encoder_parallel_spec  # pylint: disable=C0415

    return get_encoder_parallel_spec()


def _fsdp_wrap_modules(model: Any) -> tuple[str, ...]:
    """Expose decoder, MTP and vision execution units to the common FSDP planner."""
    return (
        *(f"model.visual.blocks.{index}" for index in range(len(model.model.visual.blocks))),
        *(f"model.language_model.layers.{index}" for index in range(len(model.model.language_model.layers))),
    )


def _fsdp_excluded_subtrees(model: Any) -> tuple[str, ...]:
    """Reuse the declared vision and decoder units without automatic discovery."""
    del model
    return ("model.visual", "model.language_model")


def _fsdp_order(model: Any, selected: tuple[str, ...]) -> tuple[str, ...]:
    """Prefetch vision before the language decoder whenever both are present."""
    order = _fsdp_wrap_modules(model)
    return tuple(name for name in order if name in selected) + tuple(name for name in selected if name not in order)


MODEL_ADAPTER_SPEC = ModelAdapterSpec(
    architecture="Glm5NextForConditionalGeneration",
    model_type="glm5_next",
    sharding=_sharding,
    validation=_load_validation,
    encoder_parallel=_load_encoder_parallel,
    fsdp_wrap_modules=_fsdp_wrap_modules,
    fsdp_excluded_subtrees=_fsdp_excluded_subtrees,
    fsdp_execution_order=_fsdp_order,
)
register_model_adapter(MODEL_ADAPTER_SPEC)

register_custom_model(
    TRAINING_ARCHITECTURE,
    "hyper_parallel.models.glm5_next.modeling_glm5_next",
    "Glm5NextForConditionalGeneration",
)
