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
"""Transformers GLM-5.3-Flash with the checkpoint's missing MTP training layer."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from functools import wraps
from inspect import signature
from math import isfinite
from typing import Any

import torch
from torch import nn
from transformers import Glm5NextConfig
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.glm5_next import modeling_glm5_next as hf
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextPreTrainedModel
from transformers.utils import ModelOutput

from hyper_parallel.components.losses.chunked_cross_entropy import chunked_cross_entropy
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.models.materialization import register_rebuildable_buffer


# Transformers requires explicit opt-in to reuse native conversions for local models.
register_checkpoint_conversion_mapping(
    "glm5_next", get_checkpoint_conversion_mapping("glm5_next"), overwrite=True,
)


def document_bounds(length: int, boundaries: torch.Tensor | None) -> tuple[int, ...]:
    """Resolve validated token offsets with one host read per microbatch."""
    offsets = (0, length) if boundaries is None else tuple(boundaries.reshape(-1).tolist())
    if (len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != length
            or any(not isinstance(offset, int) for offset in offsets)
            or any(lo >= hi for lo, hi in zip(offsets, offsets[1:]))):
        raise ValueError("GLM packed boundaries must be strictly increasing and span the input row")
    return offsets


def future_positions(values: torch.Tensor, offsets: tuple[int, ...], distance: int, fill: int) -> torch.Tensor:
    """Align future tokens with their source position without crossing document boundaries."""
    aligned = torch.full_like(values, fill)
    for start, end in zip(offsets, offsets[1:]):
        if end - start > distance:
            aligned[:, start:end - distance] = values[:, start + distance:end]
    return aligned


@dataclass(frozen=True)
class DocumentFragment:
    """Query interval and prefix start in the packed input row."""

    start: int
    stop: int
    document_start: int


@dataclass(frozen=True)
class DecoderInput:
    """Document resets and the query interval after modality fusion."""

    offsets: tuple[int, ...]
    fragments: tuple[DocumentFragment, ...]
    document_lengths: tuple[int, ...]
    start: int
    stop: int


def _decoder_input(offsets: tuple[int, ...], mask: torch.Tensor | None, start: int, stop: int) -> DecoderInput:
    """Treat padding as independent recurrence intervals and skip its sparse attention."""
    valid = []
    if mask is None:
        valid = list(zip(offsets, offsets[1:]))
    else:
        host_mask = mask.reshape(-1).tolist()
        for begin, end in zip(offsets, offsets[1:]):
            span = begin
            for position in range(begin, end):
                if not host_mask[position]:
                    if span < position:
                        valid.append((span, position))
                    span = position + 1
            if span < end:
                valid.append((span, end))
    fragments = tuple(
        DocumentFragment(max(start, begin), min(stop, end), begin)
        for begin, end in valid if begin < stop and end > start
    )
    resets = tuple(sorted({*offsets, *(edge for interval in valid for edge in interval)}))
    valid_lengths = {begin: end - begin for begin, end in valid}
    lengths = tuple(valid_lengths.get(begin, 0) for begin in resets[:-1])
    return DecoderInput(resets, fragments, lengths, start, stop)


@dataclass
class MtpInputs:
    """Fused token embeddings and last-layer activations for MTP."""

    embedding: torch.Tensor | None = None
    hidden: torch.Tensor | None = None


class Glm5NextMTP(nn.Module):
    """Checkpoint's extra decoder layer with ordinary residuals and a shared LM head."""

    def __init__(self, config: Glm5NextTextConfig) -> None:
        """Add the published MTP projections and reuse HF NoPE attention and MoE."""
        super().__init__()
        auxiliary = copy(config)
        auxiliary.indexer_types = [*config.indexer_types, "full"]
        width, eps = config.hidden_size, config.rms_norm_eps
        self.enorm = hf.Glm5NextTextRMSNorm(width, eps)
        self.hnorm = hf.Glm5NextTextRMSNorm(width, eps)
        self.eh_proj = nn.Linear(2 * width, width, bias=False)
        self.input_layernorm = hf.Glm5NextTextRMSNorm(width, eps)
        self.post_attention_layernorm = hf.Glm5NextTextRMSNorm(width, eps)
        self.self_attn = hf.Glm5NextTextAttention(auxiliary, config.num_hidden_layers)
        self.mlp = hf.Glm5NextTextMoE(config)
        self.shared_head = nn.Module()
        self.shared_head.norm = hf.Glm5NextTextRMSNorm(width, eps)

    def forward(
        self, hidden: torch.Tensor, next_embedding: torch.Tensor, attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Predict two tokens ahead from the trunk and the next fused embedding."""
        hidden = self.eh_proj(torch.cat((self.enorm(next_embedding), self.hnorm(hidden)), dim=-1))
        update, _, _ = self.self_attn(self.input_layernorm(hidden), attention_mask, **kwargs)
        hidden = hidden + update
        return self.shared_head.norm(hidden + self.mlp(self.post_attention_layernorm(hidden)))


class Glm5NextTextModel(hf.Glm5NextTextModel):
    """Retain the upstream decoder and append the published MTP layer."""

    def __init__(self, config: Glm5NextTextConfig) -> None:
        """Initialize HF layers and then add MTP at the next checkpoint layer index."""
        super().__init__(config)
        if config.num_nextn_predict_layers != 1:
            raise ValueError("GLM-5.3-Flash training expects one additional prediction layer")
        self.layers.append(Glm5NextMTP(config))
        self.post_init()

    @wraps(hf.Glm5NextTextModel.forward)
    def forward(
        self, *args: Any, packed_layout: DecoderInput | None = None, hp_mtp: MtpInputs | None = None,
        **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        """Keep the HF forward and expose fused inputs to MTP during training."""
        inputs_embeds = kwargs.get("inputs_embeds")
        if packed_layout is None:
            outputs = super().forward(*args, **kwargs)
        else:
            outputs = self._forward_packed(
                packed_layout, inputs_embeds=kwargs.pop("inputs_embeds"),
                attention_mask=kwargs.pop("attention_mask", None), **kwargs,
            )
        if hp_mtp is not None:
            hp_mtp.embedding = inputs_embeds
            hp_mtp.hidden = outputs.last_hidden_state
        return outputs

    def packed_attention_inputs(self, layout: DecoderInput) -> dict[str, tuple[int, ...]]:
        """Return attention inputs for the recipe-selected packed implementation.

        Args:
            layout: Global document layout and the local query interval.

        Returns:
            Empty inputs for the Transformers per-document reference path.
        """
        del layout
        return {}

    def _forward_packed(
        self, layout: DecoderInput, *, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None = None, **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        query = slice(layout.start, layout.stop)
        # Transformers can forward the processor field alongside already fused embeddings.
        kwargs.pop("mm_token_type_ids", None)
        packed_inputs = self.packed_attention_inputs(layout)
        if packed_inputs:
            if position_ids is not None and position_ids.shape[-1] == inputs_embeds.shape[1]:
                position_ids = position_ids[..., query]
            return super().forward(
                inputs_embeds=inputs_embeds[:, query],
                attention_mask={"indexed_attention": None, "linear_attention": None},
                position_ids=position_ids, **packed_inputs, **kwargs,
            )
        if layout.stop - layout.start != inputs_embeds.shape[1]:
            raise ValueError("GLM context parallelism requires the recipe's packed attention replacements")
        hidden = inputs_embeds * 0
        for fragment in layout.fragments:
            span = slice(fragment.start, fragment.stop)
            segment = super().forward(
                inputs_embeds=inputs_embeds[:, span],
                attention_mask=attention_mask[:, span] if attention_mask is not None else None,
                position_ids=position_ids[..., span] if position_ids is not None else None, **kwargs,
            )
            hidden[:, span] = segment.last_hidden_state
        return MoeModelOutputWithPast(last_hidden_state=hidden)


class Glm5NextModel(hf.Glm5NextModel):
    """Use HF media fusion and the MTP-enabled text model."""

    def __init__(self, config: Glm5NextConfig) -> None:
        """Use the upstream vision tower with the extended text tower."""
        Glm5NextPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.visual = hf.Glm5NextVisionModel._from_config(config.vision_config)  # pylint: disable=protected-access
        rotary = self.visual.rotary_pos_emb
        with torch.device("cpu"):
            inv_freq, _ = rotary.compute_axial_rope_parameters(config.vision_config)
        for name in ("inv_freq", "original_inv_freq"):
            register_rebuildable_buffer(rotary, name, value=inv_freq)
        self.language_model = Glm5NextTextModel._from_config(config.text_config)  # pylint: disable=protected-access
        self.post_init()

    def prepare_training_inputs(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, int, int]:
        """Use the full input row on a single device."""
        return input_ids, attention_mask, 0, input_ids.shape[1]


@dataclass
class Glm5NextTrainingOutput(ModelOutput):
    """Named, token-weightable objectives and detached Trainer metrics."""

    loss: dict[str, torch.Tensor] | None = None
    logits: torch.Tensor | None = None
    extra_metrics: dict[str, torch.Tensor] | None = None


_HF_FORWARD = signature(hf.Glm5NextForConditionalGeneration.forward)


class Glm5NextForConditionalGeneration(hf.Glm5NextForConditionalGeneration):
    """Add MTP training while keeping the HF generation and labeled-call APIs."""

    _keys_to_ignore_on_load_unexpected = []
    _no_split_modules = [*Glm5NextPreTrainedModel._no_split_modules, "Glm5NextMTP"]  # pylint: disable=protected-access

    def __init__(self, config: Glm5NextConfig) -> None:
        """Keep the HF output head and configure the additional training objectives."""
        Glm5NextPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        text = config.text_config
        self.model = Glm5NextModel(config)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.router_aux_loss_coef = text.router_aux_loss_coef
        self.num_experts = text.num_local_experts
        self.num_experts_per_tok = text.num_experts_per_tok
        self.mtp_weight = getattr(config, "hp_mtp_weight", 0.1)
        self.ce_chunk_size = getattr(config, "hp_ce_chunk_size", 256)
        if not isfinite(self.mtp_weight) or self.mtp_weight < 0:
            raise ValueError("GLM MTP weight must be finite and nonnegative")
        if not isinstance(self.ce_chunk_size, int) or self.ce_chunk_size < 1:
            raise ValueError("GLM ce_chunk_size must be a positive integer")
        self.post_init()

    @classmethod
    def from_config(cls, config: Glm5NextConfig, **kwargs: Any) -> Glm5NextForConditionalGeneration:
        """Construct through HyperAutoModel's custom architecture entry point."""
        return cls._from_config(config, **kwargs)

    @wraps(hf.Glm5NextForConditionalGeneration.forward)
    def forward(
        self, *args: Any, shift_labels: torch.Tensor | None = None, mtp_labels: torch.Tensor | None = None,
        packed_doc_bounds: torch.Tensor | None = None, loss_normalizer: torch.Tensor | None = None, **kwargs: Any,
    ) -> Any:
        """Use HF inputs and outputs for regular calls and named losses for packed Trainer calls."""
        if any(value is not None for value in (shift_labels, mtp_labels, packed_doc_bounds, loss_normalizer)):
            if args:
                arguments = _HF_FORWARD.bind(self, *args, **kwargs).arguments
                arguments.pop("self")
                kwargs = {**arguments.pop("kwargs", {}), **arguments}
            return self._forward_packed(
                shift_labels=shift_labels, mtp_labels=mtp_labels, packed_doc_bounds=packed_doc_bounds,
                loss_normalizer=loss_normalizer, **kwargs,
            )
        labels = kwargs.get("labels")
        if labels is None and args:
            labels = _HF_FORWARD.bind_partial(self, *args, **kwargs).arguments.get("labels")
        if labels is None or not self.training:
            return super().forward(*args, **kwargs)
        if not self.mtp_weight or labels.shape[1] <= 2:
            return super().forward(*args, **kwargs)
        return self._forward_with_mtp(args, kwargs, labels)

    def _forward_with_mtp(self, args: tuple, kwargs: dict, labels: torch.Tensor) -> Any:
        captured = MtpInputs()
        mask = args[1] if len(args) > 1 else kwargs.get("attention_mask")
        if isinstance(mask, dict):
            mask = mask["indexed_attention"]
        return_dict = kwargs.get("return_dict")
        if return_dict is None:
            return_dict = self.config.return_dict
        outputs = super().forward(*args, **{**kwargs, "hp_mtp": captured, "return_dict": True})
        next_embedding = torch.zeros_like(captured.embedding)
        next_embedding[:, :-1] = captured.embedding[:, 1:]
        valid = torch.ones_like(labels, dtype=torch.bool) if mask is None else mask.bool()
        targets = torch.full_like(labels, IGNORE_INDEX)
        targets[:, :-2] = labels[:, 2:].masked_fill(~(valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]), IGNORE_INDEX)
        hidden = self.model.language_model.layers[-1](captured.hidden, next_embedding, valid)
        mtp_sum = chunked_cross_entropy(hidden, targets, self.lm_head.weight, self.ce_chunk_size)
        outputs.loss = outputs.loss + self.mtp_weight * mtp_sum / targets.ne(IGNORE_INDEX).sum().clamp_min(1)
        return outputs if return_dict else outputs.to_tuple()

    def _forward_packed(
        self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None, *, shift_labels: torch.Tensor | None, mtp_labels: torch.Tensor | None,
        packed_doc_bounds: torch.Tensor | None,
        loss_normalizer: torch.Tensor | None, use_cache: bool | None = None, **kwargs: Any,
    ) -> Glm5NextTrainingOutput:
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("GLM packed training requires one input row")
        if use_cache or kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None:
            raise ValueError("GLM packed training requires use_cache=False and no cache state")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("GLM attention_mask must have the same shape as input_ids")
        if (shift_labels is None) != (mtp_labels is None):
            raise ValueError("GLM requires both pre-shifted targets when either is provided")
        input_ids, attention_mask, start, stop = self.model.prepare_training_inputs(input_ids, attention_mask)
        offsets = document_bounds(input_ids.shape[1], packed_doc_bounds)
        layout = _decoder_input(offsets, attention_mask, start, stop)
        captured = MtpInputs()
        kwargs.pop("return_dict", None)
        hidden = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, packed_layout=layout, hp_mtp=captured,
            return_dict=True, **kwargs,
        ).last_hidden_state
        if labels is None and shift_labels is None:
            return Glm5NextTrainingOutput(logits=self.lm_head(hidden))
        if shift_labels is None:
            if (start, stop) != (0, input_ids.shape[1]):
                raise ValueError("GLM context parallelism requires targets aligned before sharding")
            if attention_mask is not None:
                labels = labels.masked_fill(~attention_mask.bool(), IGNORE_INDEX)
            shift_labels = future_positions(labels, layout.offsets, 1, IGNORE_INDEX)
            mtp_labels = future_positions(labels, layout.offsets, 2, IGNORE_INDEX)
        next_embedding = future_positions(captured.embedding, layout.offsets, 1, 0)[:, start:stop]
        prediction = self._predict_packed_mtp(hidden, next_embedding, layout)
        return self._losses(hidden, prediction, shift_labels, mtp_labels, loss_normalizer)

    def _predict_packed_mtp(
        self, hidden: torch.Tensor, next_embedding: torch.Tensor, layout: DecoderInput,
    ) -> torch.Tensor:
        language_model = self.model.language_model
        mtp = language_model.layers[-1]
        packed_inputs = language_model.packed_attention_inputs(layout)
        if packed_inputs:
            return mtp(hidden, next_embedding, **packed_inputs)
        prediction = hidden * 0
        for fragment in layout.fragments:
            span = slice(fragment.start, fragment.stop)
            values = hidden[:, span]
            valid = torch.ones_like(values[..., 0], dtype=torch.bool)
            prediction[:, span] = mtp(values, next_embedding[:, span], valid)
        return prediction

    def _losses(
        self, hidden: torch.Tensor, prediction: torch.Tensor, shift_labels: torch.Tensor,
        mtp_labels: torch.Tensor, normalizer: torch.Tensor | None,
    ) -> Glm5NextTrainingOutput:
        main_sum = chunked_cross_entropy(hidden, shift_labels, self.lm_head.weight, self.ce_chunk_size)
        mtp_sum = chunked_cross_entropy(prediction, mtp_labels, self.lm_head.weight, self.ce_chunk_size)
        lm_tokens = shift_labels.ne(IGNORE_INDEX).sum()
        mtp_tokens = mtp_labels.ne(IGNORE_INDEX).sum()
        if normalizer is None:
            normalizer = torch.stack((lm_tokens, mtp_tokens))
        lm_norm, mtp_norm = normalizer.expand(2).clamp_min(1).unbind()
        return Glm5NextTrainingOutput(
            loss={
                "foundation_loss": main_sum / lm_norm,
                "foundation_loss_mtp": mtp_sum * self.mtp_weight / mtp_norm,
            },
            extra_metrics={
                "glm_lm_tokens": lm_tokens.float(),
                "glm_mtp_tokens": mtp_tokens.float(),
            },
        )
