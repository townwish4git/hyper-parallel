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
"""GLM's expanded HF reference layout, with shared KPool routing and CP transport."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan, causal_prefix_plan
from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.modules.attention.kpool_sparse_attention.cp_kpool_sparse_attention import (
    CPKPoolSparseAttentionModule, _TPKPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention_family import (
    kpool_parallel_spec, kpool_sharding, validate_kpool_family,
)
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.components.ops.impl.block_sparse_attention import block_token_mask
from hyper_parallel.core.utils.communication import differentiable_all_reduce
from hyper_parallel.models.replacement import module_replacement


class _ExpandedKVMixin:
    """Match HF rounding by projecting per-head KV after any CP exchange."""

    def project_query(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep Q in head space and expose the latent for indexer queries.

        Args:
            hidden_states: Local decoder states.
        """
        latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(latent).reshape(*hidden_states.shape[:2], -1, self.qk_head_dim)
        return query, latent

    def run_attention(self, inputs: tuple, sequence_layout: CSATNDPlan | None = None) -> torch.Tensor:
        """Use the HF score, probability and value projection order.

        Args:
            inputs: Query, latent KV bank and full or shared routes.
            sequence_layout: Query and key boundaries for packed or CP execution.
        """
        query, bank, index = inputs
        indices = index if self.skip_topk else index.indices
        if not self.skip_topk and sequence_layout is None and index.sequence_lengths is not None:
            sequence_layout = causal_prefix_plan(*index.sequence_lengths)
        kv = self.kv_b_proj(bank.squeeze(2)).view(*bank.shape[:2], -1, self.qk_head_dim + self.v_head_dim)
        key, value = kv.split((self.qk_head_dim, self.v_head_dim), dim=-1)
        scores = query.transpose(1, 2) @ key.permute(0, 2, 3, 1) * self.scaling
        valid = block_token_mask(indices, self.pool_size, 0, query.shape[1], sequence_layout)
        # An empty imported route must contribute zero without differentiating softmax(-inf).
        active = valid.any(-1)[:, None, :, None]
        scores = torch.where(active, scores.masked_fill(~valid[:, None], float("-inf")), 0.0)
        probs = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
        output = ((probs * active) @ value.transpose(1, 2)).transpose(1, 2).contiguous()
        if not self.skip_topk and self.training and self.indexer_loss_coeff > 0 and torch.is_grad_enabled():
            lse = scores.detach().float().logsumexp(-1).transpose(1, 2)
            loss = self.compute_indexer_loss(query, key, lse, index)
            output = aux_loss_auto_scale(output, self.indexer_loss_coeff * loss)
        return output

    def project_output(self, output: torch.Tensor) -> torch.Tensor:
        """Project the already expanded value heads.

        Args:
            output: Attention output with per-head values.
        """
        return self.o_proj(output.flatten(-2))


class GlmExpandedKPool(_ExpandedKVMixin, _TPKPoolSparseAttentionModule):
    """Expanded reference attention with optional teacher head reduction."""


_CP_PADDING = ContextVar("glm_cp_padding", default=None)


class CPGlmKPool(CPKPoolSparseAttentionModule):
    """Align indexer gradients across equally sized query shards for GLM training."""

    @wraps(CPKPoolSparseAttentionModule.forward)
    def forward(self, *args: Any, **kwargs: Any) -> tuple:
        """Scope validated right padding to this call, including checkpoint recomputation."""
        if not isinstance(kwargs.get("attention_mask"), tuple):
            return super().forward(*args, **kwargs)
        token = _CP_PADDING.set(kwargs.pop("attention_mask"))
        try:
            return super().forward(*args, **kwargs)
        finally:
            _CP_PADDING.reset(token)

    def compute_indexer_loss(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                             index: Any) -> torch.Tensor:
        """Average equal query shards before Trainer weights the loss by local valid labels.

        Args:
            query: Local attention queries.
            key: Attention key bank.
            lse: Attention log-sum-exp values.
            index: Pooled routing inputs for the indexer objective.
        """
        padding = _CP_PADDING.get()
        if padding is not None:
            mask, valid_count = padding
            indices = index.indices.masked_fill(~mask.reshape(*index.indices.shape[:2], 1), -1)
            index = replace(index, indices=indices)
        local_mean = super().compute_indexer_loss(query, key, lse, index)
        if padding is not None:
            local_mean = local_mean * mask.numel() * self.cp_context.size / valid_count
        # Backward sums the label-dependent multipliers across CP. Each query shard
        # then receives the same share of the full row weight, even with masked labels.
        return differentiable_all_reduce(local_mean, "sum", self.cp_context.mesh.get_group()) / self.cp_context.size


class CPGlmExpandedKPool(_ExpandedKVMixin, CPGlmKPool):
    """Expanded reference attention with the standard CP query partition and KL scaling."""


@module_replacement
def glm_expanded_attention(
    *, module: nn.Module, module_fqn: str = "", context: Any = None, mesh: Any = None, indexer_loss_coeff: float = 0.0,
) -> nn.Module:
    """Preserve the expanded layout when the planner binds CP members.

    Args:
        module: Source attention whose projections are reused.
        module_fqn: Path in the enclosing model.
        context: Logical parallel settings.
        mesh: Optional runtime mesh.
        indexer_loss_coeff: Auxiliary KL weight.
    """
    return build_family(glm_expanded_attention, module=module, module_fqn=module_fqn, context=context,
                        mesh=mesh, indexer_loss_coeff=indexer_loss_coeff)


register_module_family(ModuleFamily(
    name="glm_expanded_kpool", baseline=glm_expanded_attention,
    variants={"local": f"{__name__}.GlmExpandedKPool", "cp": f"{__name__}.CPGlmExpandedKPool"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    validate=validate_kpool_family, sharding=kpool_sharding, parallel_spec=kpool_parallel_spec,
))


@module_replacement
def glm_absorbed_attention(
    *, module: nn.Module, module_fqn: str = "", context: Any = None, mesh: Any = None, indexer_loss_coeff: float = 0.0,
) -> nn.Module:
    """Preserve the absorbed layout when the planner binds CP members.

    Args:
        module: Source attention whose projections are reused.
        module_fqn: Path in the enclosing model.
        context: Logical parallel settings.
        mesh: Optional runtime mesh.
        indexer_loss_coeff: Auxiliary KL weight.
    """
    return build_family(glm_absorbed_attention, module=module, module_fqn=module_fqn, context=context,
                        mesh=mesh, indexer_loss_coeff=indexer_loss_coeff)


register_module_family(ModuleFamily(
    name="glm5_next_absorbed_kpool", baseline=glm_absorbed_attention,
    variants={"local": f"{__name__}._TPKPoolSparseAttentionModule",
              "cp": f"{__name__}.CPGlmKPool"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    validate=validate_kpool_family, sharding=kpool_sharding, parallel_spec=kpool_parallel_spec,
))


def build_kpool_attention(module: nn.Module) -> nn.Module:
    """Select the same layout for the main decoder and MTP layers.

    Args:
        module: HF attention with initialized projections and indexer.
    """
    layout = getattr(module.config, "kpool_layout", "expanded")
    if layout not in ("expanded", "absorbed"):
        raise ValueError("kpool_layout must be expanded or absorbed")
    factory = glm_absorbed_attention if layout == "absorbed" else glm_expanded_attention
    return factory(module=module, indexer_loss_coeff=getattr(module.config, "indexer_loss_coeff", 0.0))
