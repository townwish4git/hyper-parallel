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
"""Random-weight Qwen VLM fixture with a shared KV bottleneck for training smoke tests."""

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf


class SmokeMLAConfig(hf.Qwen3_5MoeConfig):
    """Expose the custom architecture through HF AutoConfig."""

    model_type = "qwen36_moe_mla_vl"


class LatentAttention(hf.Qwen3_5MoeAttention):
    """Compress the shared KV representation before per-head expansion."""

    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        del self.k_proj, self.v_proj
        rank = config.hidden_size // 2
        self.kv_a_proj = nn.Linear(config.hidden_size, rank, bias=False)
        self.kv_b_proj = nn.Linear(rank, 2 * config.num_attention_heads * self.head_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor, position_embeddings: tuple, attention_mask: torch.Tensor | None,
                **kwargs: Any) -> tuple[torch.Tensor, None]:
        """Apply rotary embeddings and scaled dot product attention.

        Args:
            hidden_states: Local decoder activations.
            position_embeddings: Rotary cosine and sine tensors.
            attention_mask: Optional attention mask.
            **kwargs: Decoder options for uncached training.

        Returns:
            Projected attention output and a placeholder for attention weights.
        """
        if kwargs.get("past_key_values") is not None:
            raise ValueError("The smoke model only supports uncached training")
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, 2 * self.head_dim)
        query, gate = self.q_proj(hidden_states).view(shape).chunk(2, dim=-1)
        key, value = self.kv_b_proj(self.kv_a_proj(hidden_states)).view(shape).chunk(2, dim=-1)
        query, key = hf.apply_rotary_pos_emb(
            self.q_norm(query).transpose(1, 2), self.k_norm(key).transpose(1, 2), *position_embeddings,
        )
        output = F.scaled_dot_product_attention(
            query, key, value.transpose(1, 2), attn_mask=attention_mask, is_causal=attention_mask is None,
        )
        output = output.transpose(1, 2) * gate.sigmoid()
        return self.o_proj(output.flatten(2)), None


class Qwen3_5MoeDecoderLayer(hf.Qwen3_5MoeDecoderLayer):
    """Retain the decoder name used by the shared FSDP policy."""

    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        if config.layer_types[layer_idx] == "full_attention":
            self.self_attn = LatentAttention(config, layer_idx)


class Qwen3_6MLAForConditionalGeneration(hf.Qwen3_5MoeForConditionalGeneration):
    """Exercise trusted remote VLM loading without external model weights."""

    config_class = SmokeMLAConfig

    def __init__(self, config: SmokeMLAConfig) -> None:
        super().__init__(config)
        for index, kind in enumerate(config.text_config.layer_types):
            if kind == "full_attention":
                # The HF parent already ran post_init. New MoE expert tensors start as torch.empty.
                layer = Qwen3_5MoeDecoderLayer(config.text_config, index)
                layer.apply(self.model.language_model._init_weights)
                self.model.language_model.layers[index] = layer
