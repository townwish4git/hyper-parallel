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
"""Build ordinary and MTP-enabled Qwen vision-language models."""

from typing import Any

from transformers import AutoModelForImageTextToText

from hyper_parallel.models import HyperAutoModelForImageTextToText
from hyper_parallel.models.qwen3_5_moe.adapter.model_setup import prepare_remote_model_setup
from hyper_parallel.models.qwen3_5_moe.adapter.mtp_builder import build_qwen_mtp
from hyper_parallel.models.qwen3_5_moe.adapter.vlm_forward import (
    install_qwen_vlm_cp_forward,
    select_local_image_features,
)

__all__ = ["build_qwen_vlm", "install_qwen_vlm_cp_forward", "select_local_image_features"]


def build_qwen_vlm(pretrained_model_name_or_path: str, *, distributed_setup: Any = None,
                   use_mtp: bool = False, **kwargs: Any) -> Any:
    """Build a Qwen VLM and install its CP forward independently of batching.

    Args:
        pretrained_model_name_or_path: Model checkpoint path.
        distributed_setup: Shared parallel setup with the decoder CP degree.
        use_mtp: Build the MoE MTP decoder before loading checkpoint weights.
        **kwargs: Arguments forwarded to the standard image-text model builder.

    Returns:
        The conditional generation model with its VLM forward installed.
    """
    if use_mtp:
        return build_qwen_mtp(
            pretrained_model_name_or_path, distributed_setup=distributed_setup, multimodal=True, **kwargs,
        )
    prepare_remote_model_setup(
        pretrained_model_name_or_path, distributed_setup, kwargs, auto_model_class=AutoModelForImageTextToText,
    )
    model = HyperAutoModelForImageTextToText.from_pretrained(
        pretrained_model_name_or_path, distributed_setup=distributed_setup, **kwargs,
    )
    if model.config.model_type not in ("qwen3_5", "qwen3_5_moe", "qwen36_moe_mla_vl"):
        raise ValueError("build_qwen_vlm requires a Qwen dense or MoE multimodal model")
    cp_enabled = distributed_setup is not None and distributed_setup.mesh_context.cp_size > 1
    install_qwen_vlm_cp_forward(model, cp_enabled=cp_enabled)
    return model
