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
"""Packed GLM KDA backed by HyperParallel's sequence-aware operators."""

from __future__ import annotations

from collections.abc import Sequence
from functools import wraps
from typing import Any

import torch
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextLinearAttention

from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo
from hyper_parallel.components.ops import causal_conv1d, kda


class Glm5NextPackedKDA(Glm5NextTextLinearAttention):
    """GLM parameters and split short convolutions with HyperParallel packed KDA."""

    supports_packed_training = True

    @wraps(Glm5NextTextLinearAttention.forward)
    def forward(
        self, hidden_states: torch.Tensor, *args: Any,
        cu_seq_lens: Sequence[int] | torch.Tensor | None = None, **kwargs: Any,
    ) -> torch.Tensor:
        """Use cumulative document boundaries for short convolution and KDA.

        Args:
            hidden_states: Input representations with shape [batch, sequence, hidden].
            *args: Optional positional arguments for the Transformers forward.
            cu_seq_lens: Global cumulative token offsets starting at zero and
                ending at the full packed length. Include padding boundaries
                as separate intervals. Accepts an integer sequence or a 1D
                integer tensor. Without offsets, use the Transformers forward.
            **kwargs: Keyword arguments for the Transformers forward.

        Returns:
            Attention output in the input sequence layout.
        """
        if cu_seq_lens is None:
            return super().forward(hidden_states, *args, **kwargs)
        if isinstance(cu_seq_lens, torch.Tensor):
            if cu_seq_lens.ndim != 1 or cu_seq_lens.dtype not in (torch.int32, torch.int64):
                raise ValueError("GLM KDA cu_seq_lens must be a one-dimensional integer tensor")
            cu_seq_lens = cu_seq_lens.tolist()
        return self._packed_forward(hidden_states, tuple(cu_seq_lens))

    def _packed_forward(self, hidden_states: torch.Tensor, offsets: tuple[int, ...]) -> torch.Tensor:
        """Run the packed convolution and recurrence."""
        forget = self.forget_gate
        decay = forget.f_b_proj(forget.f_a_proj(hidden_states))
        projected = tuple(tensor.unflatten(-1, (self.num_heads, self.head_dim)) for tensor in (
            self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states), decay,
        ))
        beta = self.b_proj(hidden_states).unsqueeze(-1)
        result = self._run_recurrence(projected, beta, offsets)
        gate = self.g_b_proj(self.g_a_proj(hidden_states)).unflatten(-1, (self.num_heads, self.head_dim))
        return self.o_proj(self.o_norm(result, gate).flatten(2))

    def _run_recurrence(
        self, projected: tuple[torch.Tensor, ...], beta: torch.Tensor, offsets: tuple[int, ...],
    ) -> torch.Tensor:
        return self._apply_recurrence(projected, beta, offsets, 0, self.num_heads)

    def _apply_recurrence(
        self, projected: tuple[torch.Tensor, ...], beta: torch.Tensor, offsets: tuple[int, ...],
        head_start: int, head_stop: int,
    ) -> torch.Tensor:
        info = PackedSequenceInfo(offsets, 0, projected[0].shape[1])
        if info.end != offsets[-1]:
            raise ValueError("GLM KDA cu_seq_lens must span the full packed token row")
        forget = self.forget_gate
        begin, end = head_start * self.head_dim, head_stop * self.head_dim
        streams = tuple(
            causal_conv1d(tokens.flatten(2).to(weight.dtype), weight[begin:end], None, info)
            .to(tokens.dtype).unflatten(-1, (head_stop - head_start, self.head_dim))
            for tokens, weight in zip(projected[:3], self.conv1d.weight.chunk(3, dim=0))
        )
        return kda(
            *streams, projected[3], beta.squeeze(-1), a_log=forget.A_log[head_start:head_stop],
            dt_bias=forget.dt_bias[begin:end], lower_bound=forget.safe_gate_lower_bound, info=info,
        )
