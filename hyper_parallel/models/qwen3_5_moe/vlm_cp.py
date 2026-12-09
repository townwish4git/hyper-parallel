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
"""Image-only Qwen VLM training with contiguous decoder context parallelism."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# This adapter implements the Torch-only Qwen Transformers training contract.
import torch
from torch.nn import functional

from hyper_parallel.data.batching.build_collate_fn import OmniCollator
from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter, RuntimeInputContext
from hyper_parallel.data.constants import OMNI_CP_TOKEN_FIELDS
from hyper_parallel.models.qwen3_5.adapter.data.runtime import Qwen35PackedRuntime


class QwenVLMDataCollator:
    """Collate image-text conversations or packed documents into right-padded rows."""

    def __init__(self, mesh_context: Any = None, max_seq_len: int | None = None,
                 sequence_alignment: int = 128, packed: bool = False) -> None:
        """Align rows for contiguous CP and the GDN chunk backend.

        Args:
            mesh_context: Trainer topology, defaulting to CP=1.
            max_seq_len: Maximum padded row length accepted by the dataset.
            sequence_alignment: Global row alignment, divisible by 64 times CP.
            packed: Accept multiple conversations in each loader row.
        """
        cp_size = int(getattr(mesh_context, "cp_size", 1))
        if sequence_alignment <= 0 or sequence_alignment % (64 * cp_size):
            raise ValueError("sequence_alignment must be divisible by 64 * cp_size")
        self.packed = packed
        self.collator = OmniCollator(alignment_size=sequence_alignment, max_seq_len=max_seq_len)

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        """Validate conversations and combine media in row order.

        Args:
            samples: Processor outputs or packed rows with explicit document boundaries.

        Returns:
            Right-padded token rows and concatenated image payloads and grids.
        """
        rows = []
        has_token_types = any("mm_token_type_ids" in sample for sample in samples)
        for sample in samples:
            ids = sample["input_ids"]
            boundaries = sample.get("cu_seq_lens")
            if not self.packed and boundaries is not None and boundaries.tolist() != [0, ids.numel()]:
                raise ValueError("Qwen VLM requires one conversation per batch row")
            row = {**sample, "attention_mask": sample.get("attention_mask", torch.ones_like(ids))}
            if self.packed:
                # Image-only mRoPE derives types from token IDs after packing, including text-only documents.
                row.pop("mm_token_type_ids", None)
            elif has_token_types and "mm_token_type_ids" not in row:
                if sample.get("image_grid_thw") is not None:
                    raise ValueError("Image rows must consistently supply mm_token_type_ids")
                row["mm_token_type_ids"] = torch.zeros_like(ids)
            rows.append(row)
        return self.collator(rows)


@dataclass(frozen=True)
class QwenVLMCPInputs:
    """Global sequence fields and the local next-token interval, independent of a model."""

    start: int
    stop: int
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_type_ids: torch.Tensor | None
    targets: torch.Tensor
    cp_size: int
    sequence_offsets: tuple[int, ...] | None = None


class QwenVLMParallelBatch(OmniParallelBatch, RuntimeInputAdapter):
    """Retain global sequence metadata while slicing image-text conversations over CP.

    TP/SP, video and interior/left padding are intentionally unsupported.
    Packed rows flatten before CP and carry explicit document boundaries.
    Decoder attention/GDN may use Ulysses or KV all-gather/P2P respectively.
    Unpacked CP=1 retains native HF forward as the pure-FSDP baseline.
    """

    def __init__(self, *, mesh_context: Any, device: Any, sequence_alignment: int = 128,
                 runtime_input_adapter: Any = None, packed: bool = False, **kwargs: Any) -> None:
        """Use the same global tail alignment for the baseline and CP comparisons."""
        if mesh_context.tp_size != 1 or mesh_context.sequence_parallel:
            raise NotImplementedError("Qwen VLM P2P CP currently requires TP=1 and SP=false")
        if isinstance(sequence_alignment, bool) or not isinstance(sequence_alignment, int) or sequence_alignment <= 0:
            raise ValueError("sequence_alignment must be a positive integer")
        if sequence_alignment % (64 * mesh_context.cp_size):
            raise ValueError("sequence_alignment must be divisible by 64 * cp_size")
        self.packed = packed
        self.sequence_alignment = sequence_alignment
        super().__init__(mesh_context=mesh_context, device=device,
                         runtime_input_adapter=runtime_input_adapter or self, **kwargs)

    def runtime_input_fields(self) -> tuple[str, ...]:
        """The batch prepares its geometry after the shared runtime hook."""
        return Qwen35PackedRuntime().runtime_input_fields() if self.packed else ()

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> dict[str, Any]:
        """Keep the model-specific geometry owned by the batch adapter."""
        if self.packed:
            return Qwen35PackedRuntime().build_runtime_inputs(batch=batch, context=context)
        return {}

    def _pad(self, source: Mapping[str, Any]) -> dict[str, Any]:
        """Right-pad token fields together without truncating any image span."""
        batch = dict(source)
        ids = batch["input_ids"]
        if ids.ndim != 2 or ids.shape[0] < 1 or ids.shape[1] < 1:
            raise ValueError("Qwen VLM CP requires nonempty conversation rows")
        mask = batch.get("attention_mask", torch.ones_like(ids))
        if mask.shape != ids.shape or not bool(mask[:, 0].all()):
            raise ValueError("Qwen VLM CP requires a nonempty conversation without left padding")
        if batch["labels"].shape != ids.shape:
            raise ValueError("Qwen VLM labels must match input_ids")
        valid = mask.bool()
        if bool((valid[:, 1:] & ~valid[:, :-1]).any()):
            raise ValueError("Qwen VLM CP does not support interior padding")
        if bool((batch["labels"][~valid] != -100).any()):
            raise ValueError("Qwen VLM CP padding must not contain supervised labels")
        if self.packed:
            batch["attention_mask"] = mask
            return self._flatten_packed(batch)
        boundaries = batch.pop("cu_seq_lens", None)
        if boundaries is not None:
            row_starts = torch.arange(ids.shape[0], device=ids.device) * ids.shape[1]
            required = torch.cat((row_starts, row_starts.new_tensor([ids.numel()])))
            allowed = torch.cat((required, row_starts + valid.sum(dim=1)))
            if (boundaries.numel() < 2 or boundaries.dtype not in (torch.int32, torch.int64)
                    or not bool((boundaries[1:] > boundaries[:-1]).all())
                    or not bool(torch.isin(boundaries, allowed).all())
                    or not bool(torch.isin(required, boundaries).all())):
                raise NotImplementedError("Qwen VLM CP requires one conversation per row with optional tail padding")
        batch["attention_mask"] = mask
        pad = (-ids.shape[1]) % self.sequence_alignment
        for field, value in tuple(batch.items()):
            if torch.is_tensor(value) and value.shape == ids.shape and field not in ("pixel_values", "image_grid_thw"):
                batch[field] = functional.pad(value, (0, pad), value=-100 if field == "labels" else 0)
        batch["loss_mask"] = batch["labels"].ne(-100)
        return batch

    def _flatten_packed(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Flatten aligned rows while retaining real documents and independent padding segments."""
        ids = batch["input_ids"]
        boundaries = batch.get("cu_seq_lens")
        if (boundaries is None or boundaries.dtype not in (torch.int32, torch.int64)
                or boundaries.numel() < 2 or int(boundaries[0]) != 0 or int(boundaries[-1]) != ids.numel()
                or not bool((boundaries[1:] > boundaries[:-1]).all())):
            raise ValueError("Packed Qwen VLM requires increasing cu_seq_lens covering all rows")
        if ids.shape[1] % self.sequence_alignment:
            raise ValueError("Packed Qwen VLM rows must be aligned by QwenVLMDataCollator")
        starts = torch.arange(ids.shape[0], device=ids.device) * ids.shape[1]
        required = torch.cat((starts, starts + batch["attention_mask"].bool().sum(dim=1)))
        if not bool(torch.isin(required, boundaries).all()):
            raise ValueError("Packed Qwen VLM boundaries must isolate each row and its padding tail")
        for field in OMNI_CP_TOKEN_FIELDS.intersection(batch):
            if batch[field].shape != ids.shape:
                raise ValueError(f"Packed Qwen VLM token field {field} must match input_ids")
            batch[field] = batch[field].reshape(1, -1)
        # The first label of a document cannot be predicted by the preceding document.
        batch["labels"] = batch["labels"].clone()
        batch["labels"][0, boundaries[:-1].long()] = -100
        batch["loss_mask"] = batch["labels"].ne(-100)
        return batch

    def __call__(self, data_iterator: Any, *, external_batch: Mapping[str, Any] | None = None
                 ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Shift targets globally and retain model-independent metadata for the adapter."""
        source = external_batch if external_batch is not None else next(data_iterator)
        batch = self.tp_broadcaster.broadcast(
            self._pad(self._normalize_source_batch(source)), broadcast_all_fields=True,
        )
        cp_size = self.parallel_context.cp_world_size
        global_ids = batch["input_ids"]
        length = global_ids.shape[1] // cp_size
        start = self.parallel_context.cp_rank * length
        stop = start + length
        targets = functional.pad(batch["labels"], (0, 1), value=-100)[:, 1:][:, start:stop].contiguous()
        geometry = QwenVLMCPInputs(
            start, stop, global_ids, batch["attention_mask"], batch.get("mm_token_type_ids"), targets, cp_size,
            tuple(batch["cu_seq_lens"].tolist()) if self.packed else None,
        )
        if cp_size == 1 and not self.packed:
            runtime_inputs = self._build_runtime_inputs(batch)
            model_inputs, loss_inputs = self._split_model_and_loss_inputs(batch)
            model_inputs.update(runtime_inputs)
            model_inputs["vlm_cp_inputs"] = geometry
            self._add_chunk_targets(loss_inputs, targets)
            return model_inputs, loss_inputs
        for field, value in tuple(batch.items()):
            if (torch.is_tensor(value) and value.shape == global_ids.shape
                    and field not in ("pixel_values", "image_grid_thw")):
                batch[field] = value[:, start:stop].contiguous()
        # The native trainer counts labels[..., 1:]. This sentinel preserves that
        # contract while the forward bridge uses the already globally shifted targets.
        batch["labels"] = functional.pad(targets, (1, 0), value=-100)
        batch["loss_mask"] = batch["labels"].ne(-100)
        batch["vlm_global_input_ids"] = global_ids
        runtime_inputs = self._build_runtime_inputs(batch)
        batch.pop("vlm_global_input_ids")
        model_inputs, loss_inputs = self._split_model_and_loss_inputs(batch)
        model_inputs.update(runtime_inputs)
        model_inputs["vlm_cp_inputs"] = geometry
        self._add_chunk_targets(loss_inputs, targets)
        return model_inputs, loss_inputs

    @staticmethod
    def _add_chunk_targets(loss_inputs: dict[str, Any], targets: torch.Tensor) -> None:
        """Provide shifted targets without depending on the selected model loss adapter."""
        loss_inputs["shift_labels"] = targets
        loss_inputs["loss_mask"] = targets.ne(-100)
