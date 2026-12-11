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
"""Construct the GLM training architecture through HyperParallel's model builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import Glm5NextConfig

from hyper_parallel.models import HyperAutoModelForImageTextToText
from hyper_parallel.models.glm5_next import TRAINING_ARCHITECTURE
from hyper_parallel.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration


def load_config(
    config_path: str, *, mtp_weight: float = 0.1, ce_chunk_size: int = 256,
    indexer_loss_coeff: float = 0.01, query_chunk_size: int = 128,
) -> Glm5NextConfig:
    """Read local config and configure model-owned training options.

    Args:
        config_path: Path to a local GLM config file or its parent directory.
        mtp_weight: Contribution of the MTP objective.
        ce_chunk_size: Maximum number of token rows scored per vocabulary projection.
        indexer_loss_coeff: KPool indexer distillation coefficient.
        query_chunk_size: Maximum sparse attention query rows per chunk.
    """
    path = Path(config_path).expanduser()
    path = path / "config.json" if path.is_dir() else path
    config = Glm5NextConfig.from_json_file(str(path))
    config.architectures = [TRAINING_ARCHITECTURE]
    config._attn_implementation = "eager"  # pylint: disable=protected-access
    config._experts_implementation = "eager"  # pylint: disable=protected-access
    config.text_config.use_cache = False
    config.text_config.hp_indexer_loss_coeff = indexer_loss_coeff
    config.text_config.hp_query_chunk_size = query_chunk_size
    config.hp_mtp_weight = mtp_weight
    config.hp_ce_chunk_size = ce_chunk_size
    return config


def build_glm5_next(
    config_path: str | None = None, *, checkpoint_path: str | None = None,
    mtp_weight: float = 0.1, ce_chunk_size: int = 256,
    indexer_loss_coeff: float = 0.01, query_chunk_size: int = 128, trust_remote_code: bool = False,
    **kwargs: Any,
) -> Glm5NextForConditionalGeneration:
    """Create a scratch or pretrained GLM using the ordinary VLM Trainer path.

    Args:
        config_path: Optional local config for training from scratch.
        checkpoint_path: Optional local checkpoint directory for pretrained training.
        mtp_weight: Weight of the MTP objective.
        ce_chunk_size: Maximum number of token rows scored per vocabulary projection.
        indexer_loss_coeff: KPool indexer distillation coefficient.
        query_chunk_size: Maximum sparse attention query rows per chunk.
        trust_remote_code: Must be false for the local Transformers implementation.
        **kwargs: HyperAutoModel build options.
    """
    if trust_remote_code:
        raise ValueError("GLM training uses the local Transformers implementation")
    if (config_path is None) == (checkpoint_path is None):
        raise ValueError("Supply either a local GLM scratch config or a local checkpoint directory")
    setup = kwargs.get("distributed_setup")
    if setup is not None:
        mesh = setup.mesh_context
        if mesh.tp_size != 1 or mesh.pp_size != 1:
            raise ValueError("GLM training currently supports CP, EP and FSDP at TP1/PP1")
    if checkpoint_path is not None:
        directory = Path(checkpoint_path).expanduser().resolve()
        if not (directory / "config.json").is_file():
            raise FileNotFoundError(f"GLM checkpoint config does not exist: {directory}")
        return HyperAutoModelForImageTextToText.from_pretrained(
            str(directory), attn_implementation="eager", model_factory=Glm5NextForConditionalGeneration,
            local_files_only=True, config_overrides={
                "architectures": [TRAINING_ARCHITECTURE], "hp_mtp_weight": mtp_weight,
                "hp_ce_chunk_size": ce_chunk_size,
                "hp_indexer_loss_coeff": indexer_loss_coeff,
                "hp_query_chunk_size": query_chunk_size,
            }, **kwargs,
        )
    config = load_config(config_path, mtp_weight=mtp_weight, ce_chunk_size=ce_chunk_size,
                         indexer_loss_coeff=indexer_loss_coeff, query_chunk_size=query_chunk_size)
    return HyperAutoModelForImageTextToText.from_config(
        config, attn_implementation="eager", model_factory=Glm5NextForConditionalGeneration, **kwargs,
    )
