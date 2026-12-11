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
"""GLM sparse attention preserving the released BF16 projection/softmax order."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.modules.attention.kpool_sparse_attention.cp_kpool_sparse_attention import (
    CPKPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention import (
    KPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.pooled_sparse_utils.indexer import validate_sparse_family
from hyper_parallel.components.modules.attention.pooled_sparse_utils.parallel_layout import (
    sparse_parallel_spec, sparse_sharding,
)
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.components.ops import pooled_indexer_kl
from hyper_parallel.components.ops.impl.block_sparse_attention import block_token_mask


class _GlmNoPEMathMixin:
    """Reuse routing/transport while retaining HF's finite-precision arithmetic graph."""

    def project_attention_inputs(self, hidden_states: torch.Tensor) -> tuple:
        """Project local Q and the shared latent KV bank without absorbing weights.

        Args:
            hidden_states: Input representations in BSH layout.
        """
        latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(latent).unflatten(-1, (self.num_heads, self.qk_head_dim))
        bank = self.kv_a_layernorm(self.kv_a_proj_with_mqa(hidden_states)).unsqueeze(2)
        projected = None
        if not self.skip_topk:
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.indexer_loss_coeff > 0):
                projected = self.indexer.project(hidden_states, latent)
        return query, bank, projected

    def run_attention(self, inputs: tuple, loss_weight: float = 1.0, sequence_layout: Any = None) -> tuple:
        """Expand KV after CP gathering; bound score storage by query chunks.

        Args:
            inputs: Local Q, global latent KV, and selected block routes.
            loss_weight: CP contribution to the global indexer objective.
            sequence_layout: Optional independent packed document coordinates.
        """
        query, bank, index = inputs
        indices = index if self.skip_topk else index.indices
        expanded = self.kv_b_proj(bank.squeeze(2)).unflatten(
            -1, (self.num_heads, self.qk_head_dim + self.v_head_dim)).transpose(1, 2)
        key, value = expanded.split((self.qk_head_dim, self.v_head_dim), dim=-1)
        key = key.contiguous()
        train_indexer = not self.skip_topk and self.training and self.indexer_loss_coeff > 0 and torch.is_grad_enabled()
        outputs, teachers = [], []
        for start in range(0, query.shape[1], self.query_chunk_size):
            end = min(start + self.query_chunk_size, query.shape[1])
            scores = torch.matmul(query[:, start:end].transpose(1, 2), key.transpose(-2, -1)) * self.scaling
            valid = block_token_mask(indices, self.pool_size, start, end, sequence_layout)
            scores = scores.masked_fill(~valid[:, None], torch.finfo(scores.dtype).min)
            probabilities = scores.softmax(-1, dtype=torch.float32)
            probabilities = probabilities * valid.any(-1)[:, None, :, None]
            outputs.append(torch.matmul(probabilities.to(query.dtype), value).transpose(1, 2))
            if train_indexer:
                teachers.append(self._teacher_mass(probabilities, indices, start, end, sequence_layout))
        output = torch.cat(outputs, dim=1)
        loss = None
        if train_indexer:
            loss = self._indexer_loss(index, torch.cat(teachers, dim=1), query.shape[:2])
            output = aux_loss_auto_scale(output, self.indexer_loss_coeff * loss_weight * loss)
        return output, loss

    @torch.no_grad()
    def _teacher_mass(self, probabilities, indices, start, end, layout):
        """Pool the actual FP32 softmax before its BF16 V-matmul cast."""
        ids = indices[:, start:end]
        device = ids.device
        positions = (torch.arange(start, end, device=device) if layout is None
                     else layout.query_positions(device)[start:end])
        valid = (ids >= 0) & (ids < ((positions + 1) // self.pool_size)[None, :, None])
        tokens = ids.clamp_min(0)[..., None] * self.pool_size + torch.arange(self.pool_size, device=device)
        if layout is not None:
            tokens = tokens + layout.query_key_starts(device)[None, start:end, None, None]
        mean_probability = probabilities.mean(dim=1)
        selected = mean_probability.gather(-1, tokens.flatten(-2).clamp_max(probabilities.shape[-1] - 1).long())
        mass = selected.unflatten(-1, (ids.shape[-1], self.pool_size)).sum(-1).masked_fill(~valid, 0)
        return mass / mass.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)

    def _indexer_loss(self, index, teacher, shape):
        if index.key.shape[1] == 0:
            return sum(tensor.float().sum() * 0 for tensor in (index.query, index.key, index.weights))
        loss = pooled_indexer_kl(index.query, index.key, index.weights, index.indices, teacher,
                                pool_size=self.pool_size, query_chunk_size=self.query_chunk_size,
                                sequence_layout=index.sequence_layout)
        count = (shape[0] * max(0, shape[1] - self.pool_size + 1) if index.sequence_layout is None
                 else index.sequence_layout.valid_query_count(self.pool_size))
        return loss / max(count, 1)

    def project_output(self, output: torch.Tensor) -> torch.Tensor:
        """Apply the HF output projection after attention over expanded V.

        Args:
            output: Per-head attention output in BSHD layout.
        """
        return self.o_proj(output.flatten(-2))


class GlmNoPEModule(_GlmNoPEMathMixin, KPoolSparseAttentionModule):
    """Local GLM attention retaining released BF16 rounding boundaries."""


class GlmCPNoPEModule(_GlmNoPEMathMixin, CPKPoolSparseAttentionModule):
    """CP attention exchanging only latent KV before local HF-compatible math."""


def GlmNoPEAttention(*, config: Any, layer_idx: int, context: Any = None,
                    indexer_loss_coeff: float = 0.0, query_chunk_size: int = 128) -> nn.Module:
    """Select the complete local/CP GLM attention member during construction.

    Args:
        config: GLM text configuration.
        layer_idx: Decoder or MTP layer index.
        context: Existing job topology used to select local or CP execution.
        indexer_loss_coeff: Weight of the training-only pooled indexer objective.
        query_chunk_size: Maximum attention score rows materialized per chunk.
    """
    return build_family(GlmNoPEAttention, config=config, layer_idx=layer_idx, context=context,
                        indexer_loss_coeff=indexer_loss_coeff, query_chunk_size=query_chunk_size)


register_module_family(ModuleFamily(
    name="glm5_next_nope", baseline=GlmNoPEAttention,
    variants={"local": "hyper_parallel.models.glm5_next.components.sparse_attention.GlmNoPEModule",
              "cp": "hyper_parallel.models.glm5_next.components.sparse_attention.GlmCPNoPEModule"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    validate=validate_sparse_family, sharding=sparse_sharding, parallel_spec=sparse_parallel_spec,
))
