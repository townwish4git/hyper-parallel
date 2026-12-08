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
"""GLM-5.3-Flash image metadata, ViT bindings, and attention replacement.

The vision tower is ``model.visual`` (``Glm5NextVisionModel``): patch embedding,
axial RoPE, ``blocks.*``, ``post_layernorm``, then the merge path
(``downsample`` + ``merger``). Encoder-CP splits the patch rows before the merge
path, therefore ``encode_local`` stops at ``post_layernorm`` and ``project``
owns ``downsample`` + ``merger``. The merge groups are only complete on
Encoder-CP rank zero, where the runtime hands over the gathered rows.
"""

from __future__ import annotations

from math import prod
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextVisionAttention,
    apply_rotary_pos_emb_vision,
)
from transformers.vision_utils import get_vision_position_ids

from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.distributed.context_parallel import ulysses_head_to_seq, ulysses_seq_to_head
from hyper_parallel.distributed.encoder_parallel.attention import (
    current_encoder_attention_context,
    encoder_attention_checkpoint_contexts,
)
from hyper_parallel.distributed.encoder_parallel.contracts import (
    EncoderLocalInputs,
    EncoderParallelAdapterSpec,
    EncoderSegment,
    EncoderWorkItem,
)
from hyper_parallel.models.glm5_next.adapter.replacements import GlmVisionAttention
from hyper_parallel.models.replacement import module_replacement

_IMAGE_FIELDS = ("pixel_values", "image_grid_thw", "image_token_starts")
"""Fields the data side must provide for one image batch.

``image_token_starts`` holds each image's first decoder position in the *global*
sequence. The bridge cannot derive it from ``input_ids`` because Encoder-CP only
sees its own local slice, so the data side owns that coordinate.
"""

_SUPPORTED_ATTN_IMPLEMENTATIONS = ("eager", "sdpa")


def _require_tensor(batch: Mapping[str, Any], name: str) -> torch.Tensor:
    """Return one required tensor field or reject the batch."""
    value = batch.get(name)
    if not torch.is_tensor(value):
        raise ValueError(f"encoder image field must be a tensor; field={name}; actual_type={type(value).__name__}")
    return value


def _validate_grid(pixels: torch.Tensor, grid: torch.Tensor) -> None:
    """Check the packed patch matrix against the per-image ``(t, h, w)`` grid."""
    if pixels.ndim != 2:
        raise ValueError(
            "GLM-5.3 pixel_values must be a packed patch matrix; "
            f"actual_shape={tuple(pixels.shape)}; expected_rank=2"
        )
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError(
            "image_grid_thw must have shape (num_images, 3); "
            f"actual_shape={tuple(grid.shape)}"
        )
    if grid.shape[0] < 1:
        raise ValueError("image_grid_thw must describe at least one image")
    temporal = grid[:, 0]
    if bool((temporal != 1).any()):
        raise NotImplementedError(
            "GLM-5.3 encoder parallel v1 supports images only; "
            f"temporal_patches={temporal.tolist()}; video frames share image_token_id and are out of scope"
        )
    rows = int(grid.prod(-1).sum())
    if rows != pixels.shape[0]:
        raise ValueError(
            "pixel_values rows do not match image_grid_thw; "
            f"grid_rows={rows}; pixel_rows={pixels.shape[0]}; grid={grid.tolist()}"
        )


def _validate_starts(starts: torch.Tensor, count: int) -> list[int]:
    """Check one global decoder start position per image."""
    values = [int(value) for value in starts.reshape(-1)]
    if len(values) != count:
        raise ValueError(
            "image_token_starts must hold one entry per image; "
            f"starts={len(values)}; images={count}"
        )
    if any(value < 0 for value in values):
        raise ValueError(f"image_token_starts must be non-negative; actual={values}")
    return values


class Glm5NextVisionBridge:
    """Bind the native GLM-5.3 vision tower to one constructed model."""

    input_fields = _IMAGE_FIELDS
    payload_field = "pixel_values"

    def __init__(self, model: nn.Module) -> None:
        """Keep a direct reference to the existing vision tower."""
        backbone = getattr(model, "model", model)
        vision = getattr(backbone, "visual", None)
        if vision is None:
            raise ValueError("GLM-5.3 encoder parallel requires an enabled model.visual tower")
        self.vision = vision

    @property
    def spatial_merge_size(self) -> int:
        """Return the fixed ``m x m`` merge grouping of the connector."""
        return int(self.vision.spatial_merge_size)

    @property
    def empty_payload_shape(self) -> tuple[int, ...]:
        """Describe one packed patch row from the convolution geometry alone."""
        projection = self.vision.patch_embed.proj
        width = int(projection.in_channels * prod(int(size) for size in projection.kernel_size))
        return (width,)

    @property
    def head_counts(self) -> dict[str, int]:
        """Declare the native Q/K/V head count for Ulysses validation."""
        heads = int(self.vision.config.num_heads)
        return {"query": heads, "key": heads, "value": heads}

    def validate_training(self, options: Mapping[str, Any]) -> None:
        """Reject unsupported execution modes before deriving process groups.

        Args:
            options: Trainer microbatch, loss-layout and placement settings.
        """
        if options.get("micro_batch_size") != 1:
            raise ValueError(
                "GLM-5.3 encoder parallel requires micro_batch_size=1; "
                f"micro_batch_size={options.get('micro_batch_size')}; "
                "config_path=training.micro_batch_size"
            )
        if options.get("loss_parallel"):
            raise NotImplementedError(
                "unsupported encoder loss layout; config_path=accelerator.loss_parallel"
            )
        implementation = getattr(self.vision.config, "_attn_implementation", None)
        if implementation is not None and str(implementation) not in _SUPPORTED_ATTN_IMPLEMENTATIONS:
            raise NotImplementedError(
                "encoder parallel segments each image, so only eager and sdpa vision attention are audited; "
                f"attn_implementation={implementation}; supported={_SUPPORTED_ATTN_IMPLEMENTATIONS}"
            )
        forbidden = self._unbound_checkpoint_modules()
        if forbidden:
            raise RuntimeError(
                "encoder requires context-preserving full vision-block checkpoints; "
                f"offenders={forbidden}"
            )

    def _unbound_checkpoint_modules(self) -> list[str]:
        """List vision checkpoint wrappers that would drop the Encoder-CP replay context."""
        offenders = []
        for name, module in self.vision.named_modules():
            if not isinstance(module, CheckpointWrapper):
                continue
            bound = (
                module.checkpoint_kwargs.get("context_fn") is encoder_attention_checkpoint_contexts
                and module.checkpoint_kwargs.get("early_stop") is False
            )
            if not bound:
                offenders.append(name)
        return offenders

    def parse_images(self, batch: Mapping[str, Any]) -> tuple[EncoderWorkItem, ...]:
        """Validate the native image batch and expose complete image jobs.

        Args:
            batch: Device batch with ``pixel_values``, ``image_grid_thw`` and
                ``image_token_starts``. Video fields are rejected.

        Returns:
            One work item per image, in payload order.

        Raises:
            NotImplementedError: If the batch carries video frames or tokens.
            ValueError: If any field shape, grid row count, or decoder span is inconsistent.
        """
        for name in ("pixel_values_videos", "video_grid_thw"):
            if batch.get(name) is not None:
                raise NotImplementedError(
                    "GLM-5.3 encoder parallel v1 supports images only; "
                    f"field={name} is present and video spans are out of scope"
                )
        if not any(batch.get(name) is not None for name in _IMAGE_FIELDS):
            return ()
        pixels = _require_tensor(batch, "pixel_values")
        grid = _require_tensor(batch, "image_grid_thw")
        starts = _require_tensor(batch, "image_token_starts")
        _validate_grid(pixels, grid)
        width = self.empty_payload_shape[0]
        if pixels.shape[1] != width:
            raise ValueError(
                "pixel_values patch width does not match the vision patch embedding; "
                f"actual={pixels.shape[1]}; expected={width}"
            )
        count = int(grid.shape[0])
        start_values = _validate_starts(starts, count)
        merge = self.spatial_merge_size
        merge_area = merge * merge
        items = []
        offset = 0
        for index in range(count):
            temporal, height, patch_width = (int(value) for value in grid[index])
            # Merge blocks are cut straight out of the packed row order, exactly as upstream
            # does, so both axes must be whole multiples of the merge size. Checking only
            # ``t * h * w % m ** 2`` would let, for example, (4, 3) through with m = 2 and
            # then group rows across an image row boundary.
            if height % merge or patch_width % merge:
                raise ValueError(
                    "image height and width must divide by the connector merge size; "
                    f"item_id={index}; height={height}; width={patch_width}; merge_size={merge}"
                )
            rows = temporal * height * patch_width
            output_rows = rows // merge_area
            items.append(EncoderWorkItem(
                item_id=index,
                batch_index=0,
                sequence_length=rows,
                output_rows=output_rows,
                decoder_token_start=start_values[index],
                decoder_token_length=output_rows,
                payload_start=offset,
                payload_stop=offset + rows,
                metadata={"grid_thw": (temporal, height, patch_width)},
            ))
            offset += rows
        return tuple(items)

    def pack_payload(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                     segments: Sequence[EncoderSegment], *,
                     device: torch.device | str = "cpu") -> torch.Tensor:
        """Copy only the selected patch intervals and zero padding into one buffer.

        Args:
            batch: Native image bundle retained on its source device, or prepared local patches.
            segments: Ordered image intervals assigned to this Encoder-CP rank.
            device: Device of the packed output; CPU for training input transport.

        Returns:
            Packed patch rows with explicit zero padding and dummy rows.
        """
        if isinstance(batch, EncoderLocalInputs):
            return batch.patches
        pixels = batch.get("pixel_values")
        dtype = pixels.dtype if pixels is not None else torch.float32
        count = sum(segment.local_padded_length for segment in segments)
        packed = torch.zeros((count, *self.empty_payload_shape), dtype=dtype, device=device)
        for segment in segments:
            if segment.is_dummy or not segment.local_valid_length:
                continue
            if pixels is None:
                raise ValueError("a real image segment requires pixel_values")
            start = segment.item.payload_start + segment.local_start
            length = segment.local_valid_length
            packed[segment.packed_offset:segment.packed_offset + length].copy_(pixels[start:start + length])
        return packed

    def _segment_cos_sin(self, reference: torch.Tensor,
                         segment: EncoderSegment) -> tuple[torch.Tensor, torch.Tensor]:
        """Build this rank's axial RoPE coefficients for one segment.

        Upstream derives position ids for the whole image in merge-block order, so a
        shard reuses the same tensor and takes its own global row interval. Dummy
        segments keep all-zero positions, which is the identity rotation.
        """
        if segment.is_dummy or not segment.local_valid_length:
            position_ids = torch.zeros((segment.local_padded_length, 2), dtype=torch.long, device=reference.device)
        else:
            grid = torch.tensor([list(segment.item.metadata["grid_thw"])], dtype=torch.long, device=reference.device)
            positions = get_vision_position_ids(grid, self.spatial_merge_size)
            start = segment.local_start
            stop = start + segment.local_valid_length
            position_ids = positions[start:stop]
            pad = segment.local_padded_length - segment.local_valid_length
            if pad:
                position_ids = torch.cat((position_ids, position_ids.new_zeros((pad, 2))), dim=0)
        return self.vision.rotary_pos_emb(reference, position_ids)

    def _pack_local_inputs(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                           segments: Sequence[EncoderSegment]
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack patch rows, their RoPE coefficients, and the packed segment boundaries."""
        if isinstance(batch, EncoderLocalInputs):
            patches = batch.patches
        else:
            pixels = batch.get("pixel_values")
            device = pixels.device if pixels is not None else self.vision.patch_embed.proj.weight.device
            patches = self.pack_payload(batch, segments, device=device)
        counts = [segment.local_padded_length for segment in segments]
        total = sum(counts)
        if patches.shape[0] != total:
            raise ValueError(
                "packed patch count does not match the segment table; "
                f"packed={patches.shape[0]}; expected={total}"
            )
        hidden = self.vision.patch_embed(patches)
        cosine_parts = []
        sine_parts = []
        for segment in segments:
            cosine, sine = self._segment_cos_sin(hidden, segment)
            cosine_parts.append(cosine)
            sine_parts.append(sine)
        boundaries = [0]
        for count in counts:
            boundaries.append(boundaries[-1] + count)
        cu_seqlens = torch.tensor(boundaries, dtype=torch.int32, device=hidden.device)
        return hidden, torch.cat(cosine_parts), torch.cat(sine_parts), cu_seqlens

    def encode_local(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                     segments: Sequence[EncoderSegment]) -> torch.Tensor:
        """Run patch embedding, the ViT blocks and the final norm on packed shards.

        Args:
            batch: Prepared local patches, or a native bundle for direct callers.
            segments: This Encoder-CP rank's padded image shards.

        Returns:
            Local packed pre-merge hidden rows.
        """
        hidden, cosine, sine, cu_seqlens = self._pack_local_inputs(batch, segments)
        for block in self.vision.blocks:
            hidden = block(hidden, cu_seqlens=cu_seqlens, position_embeddings=(cosine, sine))
        return self.vision.post_layernorm(hidden)

    def _merge_patches(self, hidden: torch.Tensor) -> torch.Tensor:
        """Group rows into ``m x m`` blocks and run the native connector."""
        merge = self.spatial_merge_size
        area = merge * merge
        if hidden.shape[0] % area:
            raise ValueError(
                "pre-merge rows must divide evenly into connector merge groups; "
                f"rows={hidden.shape[0]}; merge_area={area}"
            )
        grouped = hidden.view(-1, merge, merge, hidden.shape[-1]).permute(0, 3, 1, 2)
        downsampled = self.vision.downsample(grouped).view(-1, self.vision.config.out_hidden_size)
        return self.vision.merger(downsampled)

    def project(self, hidden: torch.Tensor, item: EncoderWorkItem | None) -> torch.Tensor:
        """Run the native connector on Encoder-CP rank zero, or a graph-connected dummy elsewhere.

        Args:
            hidden: Complete pre-merge rows for a real image, or local rows for a dummy.
            item: Real image geometry, or None for a zero-valued dummy call.

        Returns:
            Merged feature rows with an autograd path to the vision tower.
        """
        if item is None:
            merge = self.spatial_merge_size
            # One dummy image is enough to keep every connector parameter in the graph.
            return self._merge_patches(hidden[:1].expand(merge * merge, -1) * 0.0)
        feature = self._merge_patches(hidden)
        if feature.shape[0] != item.output_rows:
            raise ValueError(
                "connector output does not match the planned rows; "
                f"item_id={item.item_id}; actual_rows={feature.shape[0]}; expected_rows={item.output_rows}"
            )
        return feature

    def estimate_work_cost(self, items: Sequence[EncoderWorkItem],
                           encoder_cp_size: int) -> dict[int, float]:
        """Estimate ViT matrix FLOPs for FLOPs-balanced Encoder-DP buckets.

        The attention term stays quadratic in the packed sequence length; the
        linear term covers QKV/output projections and the gated MLP, matching
        the DeepSeek V4.1 reference cost model.

        Args:
            items: Images to assign to Encoder-DP buckets.
            encoder_cp_size: Common sequence-sharding degree of those buckets.

        Returns:
            Positive cost in arbitrary FLOP units for every image ID.
        """
        width = int(self.vision.config.hidden_size)
        blocks = list(self.vision.blocks)
        linear = sum(8 * width * width + 6 * width * int(block.mlp.down_proj.in_features)
                     for block in blocks)
        quadratic = 4 * len(blocks) * width
        return {
            item.item_id: (quadratic * item.sequence_length ** 2
                           + linear * item.sequence_length) / encoder_cp_size
            for item in items
        }

    @property
    def projector_patch_count(self) -> int:
        """Number of raster patches merged into each decoder row."""
        return self.spatial_merge_size ** 2

    def projector_input_indices(self, item: EncoderWorkItem, start: int,
                                stop: int) -> torch.Tensor:
        """Map merged rows to their raster patch indices.

        GLM-5.3 groups merge blocks straight out of the packed row order, so
        row ``i`` consumes patch rows ``[i * area, (i + 1) * area)`` and no
        spatial padding index (-1) can occur.

        Args:
            item: Image geometry for the spatial merge.
            start: First requested output row within the image.
            stop: Exclusive end of the requested output rows.
        """
        if not 0 <= start <= stop <= item.output_rows:
            raise ValueError(
                "projector row interval is outside the image; "
                f"item_id={item.item_id}; start={start}; stop={stop}; rows={item.output_rows}"
            )
        area = self.projector_patch_count
        return torch.arange(start * area, stop * area, dtype=torch.int64)

    def project_blocks(self, blocks: torch.Tensor) -> torch.Tensor:
        """Project pre-grouped merge blocks through the native connector.

        Args:
            blocks: Spatial patches in [output_rows, patches_per_block, channels] order.
        """
        area = self.projector_patch_count
        if blocks.ndim != 3 or blocks.shape[1] != area:
            raise ValueError(
                "projector blocks must be [rows, patches_per_block, channels]; "
                f"shape={tuple(blocks.shape)}; patches_per_block={area}"
            )
        return self._merge_patches(blocks.reshape(-1, blocks.shape[-1]))

    @staticmethod
    def feature_interval(item: EncoderWorkItem, token_start: int,
                         token_stop: int) -> tuple[int, int]:
        """Map a decoder token interval to merged feature rows.

        The GLM-5.3 decoder stores one token per merged row without separators,
        so the mapping is linear and only needs clamping to the image span.

        Args:
            item: Image token span and spatial output geometry.
            token_start: First token owned by this decoder rank.
            token_stop: Exclusive end of the decoder token interval.
        """
        rows = item.output_rows
        return (
            min(max(token_start - item.decoder_token_start, 0), rows),
            min(max(token_stop - item.decoder_token_start, 0), rows),
        )


class Glm5NextEncoderParallelAttention(GlmVisionAttention):
    """Trunk fused vision attention plus one segmented Ulysses path.

    Without an active encoder attention context this is the recipe's registered
    implementation, so it must reproduce the trunk fused attention exactly.
    Only the active Encoder-CP branch differs from the trunk implementation.
    """

    def __init__(self, module: Glm5NextVisionAttention, *, module_fqn: str) -> None:
        """Retain the source projections and record the final module path.

        Args:
            module: Native visual attention module to replace.
            module_fqn: Final path used by execution diagnostics.
        """
        super().__init__(module)
        self.module_fqn = module_fqn
        self.train(module.training)

    @classmethod
    def from_source(cls, source: Glm5NextVisionAttention, *,
                    module_fqn: str) -> "Glm5NextEncoderParallelAttention":
        """Retain source projections, parameter names, dtype, and training state.

        Args:
            source: Native visual attention module to replace.
            module_fqn: Final path used by execution diagnostics.
        """
        return cls(source, module_fqn=module_fqn)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                max_seqlen: int | None = None, **kwargs: Any) -> torch.Tensor:
        """Use native packed attention outside an active encoder execution.

        Args:
            hidden_states: Local image patch states.
            cu_seqlens: Packed image boundaries of the local segment table.
            position_embeddings: Axial RoPE cosine and sine for the local rows.
            max_seqlen: Maximum packed sequence length, unused by the segmented path.
        """
        context = current_encoder_attention_context()
        if context is None:
            return super().forward(hidden_states, cu_seqlens, position_embeddings=position_embeddings,
                                   max_seqlen=max_seqlen, **kwargs)
        context.record(self.module_fqn)
        count = hidden_states.shape[0]
        query, key, value = (
            tensor.reshape(count, self.num_heads, self.head_dim)
            for tensor in self.qkv(hidden_states).chunk(3, dim=-1)
        )
        query = self.q_norm(query)
        key = self.k_norm(key)
        if position_embeddings is None:
            raise ValueError(
                "segmented vision attention requires position embeddings; "
                f"module_fqn={self.module_fqn}"
            )
        cosine, sine = position_embeddings
        query, key = apply_rotary_pos_emb_vision(query, key, cosine, sine)
        context.validate_runtime_head_counts(
            module_fqn=self.module_fqn, query_heads=query.shape[1],
            key_heads=key.shape[1], value_heads=value.shape[1],
        )
        outputs = []
        for segment in context.segments:
            start = segment.packed_offset
            stop = start + segment.local_padded_length
            q = ulysses_seq_to_head(query[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            k = ulysses_seq_to_head(key[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            v = ulysses_seq_to_head(value[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            global_length = segment.local_padded_length * context.cp_mesh.size()
            key_length = global_length if segment.is_dummy else segment.item.sequence_length
            attended = _segmented_attention(self, q, k, v, key_length=key_length)
            outputs.append(ulysses_head_to_seq(attended, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh))
        return self.proj(torch.cat(outputs, dim=0).reshape(count, -1))


def _segmented_attention(module: Glm5NextVisionAttention, query: torch.Tensor, key: torch.Tensor,
                         value: torch.Tensor, key_length: int | None = None) -> torch.Tensor:
    """Attend one image without materializing its padding mask.

    Args:
        module: Owning vision attention module.
        query: Query rows in sequence/head/dimension order, including padding.
        key: Key rows in the same order.
        value: Value rows in the same order.
        key_length: Valid key/value prefix length, or None for a complete image.

    Returns:
        Attended rows in sequence/head/dimension order.
    """
    if key_length is not None:
        key = key[:key_length]
        value = value[:key_length]
    heads, head_dim = query.shape[1:]
    query = query.transpose(0, 1).contiguous().view(1, heads, query.shape[0], head_dim)
    key = key.transpose(0, 1).contiguous().view(1, heads, key.shape[0], head_dim)
    value = value.transpose(0, 1).contiguous().view(1, heads, value.shape[0], head_dim)
    if query.device.type == "npu":
        return _npu_vision_attention(module, query, key, value).squeeze(0)
    output = functional.scaled_dot_product_attention(  # pylint: disable=not-callable
        query, key, value, is_causal=False, scale=module.scaling,
    )
    return output.squeeze(0).transpose(0, 1)


def _npu_vision_attention(module: Glm5NextVisionAttention, query: torch.Tensor, key: torch.Tensor,
                          value: torch.Tensor) -> torch.Tensor:
    """Run bidirectional fused attention on canonical BNSD tensors."""
    # The NPU extension is optional for CPU/GPU vision and checkpoint tests.
    from hyper_parallel.components.functional.npu_fusion_attention import (  # pylint: disable=C0415
        npu_fusion_attention_forward,
    )

    output, _ = npu_fusion_attention_forward(
        module, query, key, value, attention_mask=None,
        dropout=0.0, scaling=query.shape[-1] ** -0.5,
        is_causal=False, sparse_mode=0,
        pre_tokens=2147483647, next_tokens=2147483647,
    )
    return output


@module_replacement
def replace_vision_attention(*, module: Glm5NextVisionAttention,
                             module_fqn: str, context: Any) -> Glm5NextEncoderParallelAttention:
    """Install the visual attention replacement independent of runtime mode."""
    del context
    return Glm5NextEncoderParallelAttention.from_source(module, module_fqn=module_fqn)


def get_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Declare model-owned visual boundaries and the runtime bridge."""
    return EncoderParallelAdapterSpec(
        isolated_subtrees=("model.visual",),
        attention_pattern="model.visual.blocks.*.attn",
        replacement_attention_type=Glm5NextEncoderParallelAttention,
        bind=Glm5NextVisionBridge,
    )


__all__ = [
    "Glm5NextEncoderParallelAttention",
    "Glm5NextVisionBridge",
    "get_encoder_parallel_spec",
    "replace_vision_attention",
]
