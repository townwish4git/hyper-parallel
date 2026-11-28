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
"""Model-owned loss protocol for QSA/KPool training with the existing Trainer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.components.losses.aux_loss import bind_aux_loss_scale
from hyper_parallel.components.losses.model_output import ModelOutputLoss
from hyper_parallel.core.utils.communication import differentiable_all_reduce
from hyper_parallel.data.constants import IGNORE_INDEX


class PooledSparseCausalLMLoss(ModelOutputLoss):
    """Normalize HF CE and injected indexer KL over the same CP sample.

    Trainer still owns local token counts and optimizer-step normalization.
    CP SUM's backward combines those local weights before reaching CE and KL,
    so zero-supervision ranks can still train their indexer. FSDP already
    reduces replicated parameters over DP*CP; no extra gradient hook is added.
    """

    def __init__(self) -> None:
        """Start unbound; the existing Trainer injects the model's CP group."""
        super().__init__()
        self.cp_group = None
        self.cp_degree = 1

    def bind_model(self, model: nn.Module, distributed_setup: Any) -> None:
        """Borrow CP and reject unintegrated router objectives before training."""
        mesh = distributed_setup.mesh_context
        self.cp_degree = mesh.cp_size
        if self.cp_degree > 1:
            self.cp_group = mesh.device_mesh["cp"].get_group()
            config = getattr(model.config, "text_config", model.config)
            if config.output_router_logits:
                raise ValueError("Pooled sparse CP has not integrated global MoE load-balancing statistics")

    def prepare_model_inputs(self, model_inputs: Mapping[str, Any],
                             loss_inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Apply the Trainer's label mask and pass HF the CP-global CE denominator."""
        targets = loss_inputs.get("shift_labels")
        if targets is None:
            raise ValueError("Pooled sparse training requires globally aligned shift_labels before token sharding")
        mask = loss_inputs.get("loss_mask")
        if mask is not None:
            if mask.shape != targets.shape:
                raise ValueError("loss_mask must match shift_labels")
            targets = targets.masked_fill(~mask.to(torch.bool), IGNORE_INDEX)
        count = targets.ne(IGNORE_INDEX).sum()
        if self.cp_degree > 1:
            dist.all_reduce(count, group=self.cp_group)
            if count.item() == 0:
                raise ValueError("A complete CP sample must contain at least one LM-supervised token")
            if model_inputs.get("output_router_logits"):
                raise ValueError("Pooled sparse CP does not support router loss")
        return {**model_inputs, "labels": targets, "shift_labels": targets,
                "num_items_in_batch": count.clamp_min(1)}

    def forward(self, *, model_output: Any, labels: torch.Tensor | None,
                valid_token_count: torch.Tensor | None = None) -> torch.Tensor:
        """Sum local CE contributions; bind KL to the adjoint of that sum."""
        if self.cp_degree > 1:
            # Trainer binds the returned scalar later. During backward this
            # inner hook runs after CP SUM and replaces the local token weight
            # with its CP sum. The attention module already uses global KL counts.
            bind_aux_loss_scale(model_output.loss)
            model_output.loss = differentiable_all_reduce(model_output.loss, "sum", self.cp_group)
        return super().forward(model_output=model_output, labels=labels,
                               valid_token_count=valid_token_count)
