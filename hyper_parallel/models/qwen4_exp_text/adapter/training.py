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
"""Keep packed training metadata out of HF dense mask and loss-only kwargs."""

from functools import wraps
from typing import Any

from torch import nn

from hyper_parallel.components.modules.attention.qwen_sparse_attention.qwen_sparse_attention import (
    QwenSparseAttentionModule,
)
from hyper_parallel.distributed import inner_wrapper
from hyper_parallel.distributed._builder.forward_rewriter import _ForwardRewriteRequest


@inner_wrapper
def packed_text_forward(target_module: nn.Module, mesh: Any, tp_mesh: Any,
                        cp_mesh: Any, ep_mesh: Any) -> _ForwardRewriteRequest:
    """Adapt the HF text decoder after selecting packed-capable attention modules.

    The enclosing HF language model still owns logits and causal LM loss.
    Only indexed-attention text layers are accepted; recurrent document reset
    must be integrated before a mixed GDN/KDA model uses packed input.
    """
    del mesh, tp_mesh, cp_mesh, ep_mesh
    layers = getattr(target_module, "layers", ())
    if not layers or any(not isinstance(getattr(layer, "self_attn", None), QwenSparseAttentionModule)
                         for layer in layers):
        raise ValueError("Packed training requires QwenSparseAttentionModule in every text decoder layer")
    if getattr(target_module.config, "ple_layer_ids", None):
        raise ValueError("Packed Qwen4 PLE history reset has not been integrated")
    original_forward = target_module.forward

    @wraps(original_forward)
    def forward(*args: Any, attention_mask: Any = None, **kwargs: Any) -> Any:
        """Preserve the HF decoder while forwarding sparse document metadata."""
        # HF forwards loss kwargs through the decoder; they must not reach
        # attention. The outer LM retains its own kwargs for the actual loss.
        kwargs.pop("shift_labels", None)
        kwargs.pop("num_items_in_batch", None)
        if kwargs.get("actual_seq_len") is not None:
            if attention_mask is not None:
                raise ValueError("Packed sparse training uses document boundaries, not an explicit attention mask")
            if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
                raise ValueError("Packed sparse training does not support KV cache")
            attention_mask = {"indexed_attention": None, "linear_attention": None}
        return original_forward(*args, attention_mask=attention_mask, **kwargs)

    return _ForwardRewriteRequest(target_module, forward)
