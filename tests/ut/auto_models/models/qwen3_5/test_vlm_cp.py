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
"""Regression tests for independent Qwen image-text batch rows."""

from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

import torch
from transformers import (
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration,
)

from hyper_parallel.components.functional.npu_fusion_attention import resolve_packed_sequence_lengths
from hyper_parallel.components.modules import GatedDeltaNet, GatedGroupedQueryAttention
from hyper_parallel.data.batching import FixedBatchDataLoader, OmniPackingLoader
from hyper_parallel.data.batching.packing import SamplePacker
from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.models.qwen3_5_moe.vlm_cp import QwenVLMDataCollator, QwenVLMParallelBatch
from hyper_parallel.models.qwen3_5_moe.adapter.encoder_parallel import QwenVisionBridge
from hyper_parallel.models.qwen3_5_moe.adapter.vlm import (
    _vlm_positions, install_qwen_vlm_cp_forward, select_local_image_features,
)


class _EncodedDocuments(list):
    """Expose the Omni dataset lifecycle for already processed test documents."""

    @staticmethod
    def encode_selected_sample(sample: dict) -> dict:
        """Return one already processed document."""
        return sample

    @staticmethod
    def encode_batch(batch: dict) -> dict:
        """Keep the packed processor tensors unchanged."""
        return batch


def _cpu_document_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Supply a CPU oracle for the NPU-only GQA attention kernel."""
    del module, attention_mask
    ends, _ = resolve_packed_sequence_lengths(kwargs, query.shape[2], key.shape[2])
    ends = ends or [query.shape[2]]
    outputs = []
    start = 0
    for end in ends:
        # PyTorch exposes SDPA as a compiled callable which pylint cannot infer.
        outputs.append(torch.nn.functional.scaled_dot_product_attention(  # pylint: disable=not-callable
            query[:, :, start:end], key[:, :, start:end], value[:, :, start:end],
            is_causal=True, enable_gqa=True, scale=scaling,
        ))
        start = end
    return torch.cat(outputs, dim=2).transpose(1, 2), None


def _batcher(cp_size: int, rank: int = 0, packed: bool = False) -> QwenVLMParallelBatch:
    """Build a CPU adapter without launching distributed workers."""
    mesh = SimpleNamespace(cp_size=cp_size, tp_size=1, sequence_parallel=False)
    context = DataLoaderParallelContext(distributed_enabled=True, cp_rank=rank, cp_world_size=cp_size)
    return QwenVLMParallelBatch(mesh_context=mesh, device="cpu", dataloader_context=context, packed=packed)


def _samples() -> list[dict[str, torch.Tensor]]:
    """Place differently sized images around the CP cut and include a text row."""
    samples = []
    for length, start, grid in ((80, 63, [1, 4, 2]), (70, 4, [1, 2, 2]), (20, 0, None)):
        ids = torch.ones(length, dtype=torch.long)
        sample = {"input_ids": ids, "labels": torch.arange(length) % 12}
        if grid is not None:
            ids[start - 1] = 14
            ids[start:start + grid[1] * grid[2] // 4] = 15
            sample["image_grid_thw"] = torch.tensor([grid])
            sample["pixel_values"] = torch.randn(grid[1] * grid[2], 24)
        sample["mm_token_type_ids"] = ids.eq(15).long()
        samples.append(sample)
    return samples


def _tiny_model(moe: bool = False) -> torch.nn.Module:
    """Build a small native Dense or MoE VLM with image-aware rotary positions."""
    config_class = Qwen3_5MoeConfig if moe else Qwen3_5Config
    model_class = Qwen3_5MoeForConditionalGeneration if moe else Qwen3_5ForConditionalGeneration
    config = config_class.from_dict({
        "image_token_id": 15, "video_token_id": 16, "vision_start_token_id": 14,
        "text_config": {
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16, "vocab_size": 32, "hidden_size": 16,
            "intermediate_size": 32, "num_hidden_layers": 1,
            "layer_types": ["full_attention"], "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8,
            "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1],
                                "partial_rotary_factor": 1.0},
        },
        "vision_config": {
            "depth": 1, "hidden_size": 16, "out_hidden_size": 16, "intermediate_size": 32,
            "num_heads": 2, "in_channels": 3, "patch_size": 2, "temporal_patch_size": 2,
            "spatial_merge_size": 2, "num_position_embeddings": 16,
        },
    })
    return model_class(config).eval()


class TestQwenVLMCP(TestCase):
    """Check the configured loader, target alignment and image feature gradients."""

    def test_loader_and_cp_targets(self) -> None:
        """Every row retains its cross-rank target and ignores its padding tail."""
        for count in (1, 2, 3):
            samples = _samples()[:count]
            loader = FixedBatchDataLoader(samples, batch_size=count, collate_fn=QwenVLMDataCollator())
            batch = next(iter(loader))
            baseline, baseline_loss = _batcher(1)(iter([batch]))
            targets = []
            for rank in (0, 1):
                model, loss = _batcher(2, rank)(iter([batch]))
                self.assertEqual(model["input_ids"].shape, (count, 64))
                targets.append(loss["shift_labels"])
                self.assertEqual(loss["loss_mask"].sum(), model["labels"][:, 1:].ne(-100).sum())
            torch.testing.assert_close(torch.cat(targets, dim=1), baseline_loss["shift_labels"])
            self.assertEqual(baseline["input_ids"].shape, (count, 128))
            for index, sample in enumerate(samples):
                length = sample["input_ids"].numel()
                torch.testing.assert_close(baseline_loss["shift_labels"][index, :length - 1], sample["labels"][1:])
                self.assertTrue(baseline_loss["shift_labels"][index, length - 1:].eq(-100).all())

    def test_image_routing_and_gradients(self) -> None:
        """Route a split image and an earlier image in another row without mixing them."""
        batch = QwenVLMDataCollator()(_samples())
        bridge = QwenVisionBridge.__new__(QwenVisionBridge)
        bridge.image_token_id = 15
        bridge.merge_size = 2
        bridge.vision = SimpleNamespace(config=SimpleNamespace(in_channels=3, temporal_patch_size=2, patch_size=2))
        parsed_batch = dict(batch)
        parsed_batch.pop("cu_seq_lens")
        items = bridge.parse_images(parsed_batch)
        self.assertEqual([(item.batch_index, item.decoder_token_start) for item in items], [(0, 63), (1, 4)])
        features = [torch.tensor([[11.0], [12.0]], requires_grad=True), torch.tensor([[21.0]], requires_grad=True)]
        outputs = []
        for rank in (0, 1):
            model, _ = _batcher(2, rank)(iter([batch]))
            hidden = torch.zeros(3, 64, 1, requires_grad=True)
            outputs.append(select_local_image_features(list(zip(items, features)), model["vlm_cp_inputs"],
                                                       hidden, model["input_ids"], 15))
        combined = torch.cat(outputs, dim=1)
        self.assertEqual(combined[0, 63:65, 0].tolist(), [11.0, 12.0])
        self.assertEqual(combined[1, 4, 0].item(), 21.0)
        self.assertEqual(combined[2].sum().item(), 0.0)
        combined.sum().backward()
        for feature in features:
            torch.testing.assert_close(feature.grad, torch.ones_like(feature))

    def test_reject_packed_and_invalid_padding(self) -> None:
        """Reject actual packed documents while accepting ordinary padding boundaries."""
        samples = _samples()
        samples[0]["cu_seq_lens"] = torch.tensor([0, 30, 80])
        with self.assertRaisesRegex(ValueError, "one conversation"):
            QwenVLMDataCollator()(samples)
        batch = QwenVLMDataCollator()(_samples())
        batch["cu_seq_lens"] = torch.tensor([0, 30, 80, 128, 198, 256, 276, 384])
        with self.assertRaisesRegex(NotImplementedError, "one conversation"):
            _batcher(1)(iter([batch]))

    def test_native_forward_backward_matches_independent_rows(self) -> None:
        """Compare batched multimodal logits and token-weighted gradients to native HF."""
        self._assert_native_parity(False)

    def test_moe_native_parity(self) -> None:
        """Compare MoE image-text batching to the same native per-row oracle."""
        self._assert_native_parity(True)

    def _assert_native_parity(self, moe: bool) -> None:
        reference = _tiny_model(moe)
        actual = deepcopy(reference)
        install_qwen_vlm_cp_forward(actual, cp_enabled=False)
        samples = _samples()
        batch = QwenVLMDataCollator()(samples)
        model_inputs, loss_inputs = _batcher(1)(iter([batch]))
        output = actual(**model_inputs, use_cache=False)
        reference_sum = 0
        for row, sample in enumerate(samples):
            inputs = {key: value.unsqueeze(0) if key in ("input_ids", "labels", "mm_token_type_ids") else value
                      for key, value in sample.items()}
            result = reference(**inputs, use_cache=False)
            length = sample["input_ids"].numel()
            torch.testing.assert_close(output.logits[row, :length], result.logits[0], atol=2e-6, rtol=2e-5)
            reference_sum = reference_sum + result.loss * (length - 1)
        reference_loss = reference_sum / loss_inputs["loss_mask"].sum()
        torch.testing.assert_close(output.loss, reference_loss)
        output.loss.backward()
        reference_loss.backward()
        for name, parameter in actual.named_parameters():
            reference_gradient = dict(reference.named_parameters())[name].grad
            if reference_gradient is not None:
                torch.testing.assert_close(parameter.grad, reference_gradient, atol=2e-6, rtol=2e-5)

    def test_text_only_zero_supervision_has_vision_gradients(self) -> None:
        """A pure-text zero-loss batch still participates in visual backward."""
        model = _tiny_model()
        install_qwen_vlm_cp_forward(model, cp_enabled=False)
        sample = _samples()[-1]
        sample["labels"].fill_(-100)
        batch, _ = _batcher(1)(iter([QwenVLMDataCollator()([sample, sample])]))
        output = model(**batch, use_cache=False)
        self.assertEqual(output.loss.item(), 0.0)
        output.loss.backward()
        for parameter in model.model.visual.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.abs().sum().item(), 0.0)

    def test_chunked_loss_matches_full_logits(self) -> None:
        """Chunked CE consumes the same once-shifted multirow targets."""
        model = _tiny_model()
        install_qwen_vlm_cp_forward(model, cp_enabled=False)
        batch, loss = _batcher(1)(iter([QwenVLMDataCollator()(_samples())]))
        reference = model(**batch, use_cache=False)
        actual = model(**batch, chunk_loss_targets=loss["shift_labels"],
                       chunk_loss_mask=loss["loss_mask"], chunk_loss_chunk_size=16, chunk_loss_ignore_index=-100)
        torch.testing.assert_close(actual.loss_sum / actual.valid_token_count, reference.loss)
        reference.loss.backward()
        reference_gradient = model.model.visual.patch_embed.proj.weight.grad.clone()
        model.zero_grad(set_to_none=True)
        (actual.loss_sum / actual.valid_token_count).backward()
        torch.testing.assert_close(model.model.visual.patch_embed.proj.weight.grad, reference_gradient)

    def test_legacy_row_boundaries_preserve_tail_padding(self) -> None:
        """Older callers may describe each padded row with only its outer boundaries."""
        batch = QwenVLMDataCollator()(_samples())
        batch["cu_seq_lens"] = torch.tensor([0, 128, 256, 384])
        _, loss = _batcher(1)(iter([batch]))
        self.assertEqual(loss["loss_mask"].sum().item(), 79 + 69 + 19)

    def test_image_grid_cannot_consume_tokens_from_another_row(self) -> None:
        """Reject a grid whose feature count would spill into the next sample."""
        batch = QwenVLMDataCollator()(_samples())
        batch.pop("cu_seq_lens")
        batch["image_grid_thw"] = torch.tensor([[1, 6, 2]])
        bridge = QwenVisionBridge.__new__(QwenVisionBridge)
        bridge.image_token_id = 15
        bridge.merge_size = 2
        bridge.vision = SimpleNamespace(config=SimpleNamespace(in_channels=3, temporal_patch_size=2, patch_size=2))
        with self.assertRaisesRegex(ValueError, "Image token span"):
            bridge.parse_images(batch)


class TestQwenVLMPackedBatch(TestCase):
    """Exercise flattened image-text documents and globally aligned CP targets."""

    @staticmethod
    def _packed_rows() -> tuple[list[dict], list[list[dict]]]:
        samples = _samples()
        documents = [[samples[1], samples[2]], [samples[0], samples[2]], [samples[2]]]
        rows = [SamplePacker().pack_selected_samples(group) for group in documents]
        return rows, documents

    def test_flattened_targets_and_cp_boundaries(self) -> None:
        """Preserve each document target while cutting through a document and image."""
        rows, documents = self._packed_rows()
        for count in (1, 2, 3):
            batch = QwenVLMDataCollator(packed=True)(rows[:count])
            full, loss = _batcher(1, packed=True)(iter([batch]))
            self.assertEqual(full["input_ids"].shape, (1, count * 128))
            expected = torch.full((1, count * 128), -100, dtype=torch.long)
            for row, group in enumerate(documents[:count]):
                offset = row * 128
                for document in group:
                    length = document["labels"].numel()
                    expected[0, offset:offset + length - 1] = document["labels"][1:]
                    offset += length
            torch.testing.assert_close(loss["shift_labels"], expected)
            shards = []
            for rank in (0, 1):
                local, local_loss = _batcher(2, rank, packed=True)(iter([batch]))
                shards.append(local_loss["shift_labels"])
                self.assertEqual(local["packed_sequence_info"].global_offsets, tuple(batch["cu_seq_lens"].tolist()))
                self.assertEqual(local_loss["loss_mask"].sum(), local["labels"][:, 1:].ne(-100).sum())
            torch.testing.assert_close(torch.cat(shards, dim=1), expected)
            if count == 3:
                self.assertTrue(local["packed_sequence_info"].continues_previous)
                self.assertEqual(full["input_ids"][0, 191:193].tolist(), [15, 15])

    def test_omni_packing_loader_preserves_documents_and_images(self) -> None:
        """Run the recipe loader lifecycle through collating and CP preparation."""
        samples = _samples()
        samples[-1].pop("mm_token_type_ids")
        loader = OmniPackingLoader(
            _EncodedDocuments(samples), batch_size=2, dp_world_size=1, max_seq_len=128,
            min_buffered_samples=3, drop_last=False, collate_fn=QwenVLMDataCollator(packed=True),
        )
        batch = next(iter(loader))
        inputs, loss = _batcher(1, packed=True)(iter([batch]))
        self.assertEqual(inputs["input_ids"].shape, (1, 256))
        self.assertEqual(loss["loss_mask"].sum(), sum(sample["labels"].numel() - 1 for sample in samples))
        self.assertEqual(inputs["image_grid_thw"].shape, (2, 3))
        self.assertEqual(inputs["pixel_values"].shape, (12, 24))

    def test_mrope_resets_per_conversation(self) -> None:
        """Compare packed positions to independent native image-text positions."""
        rows, documents = self._packed_rows()
        batch = QwenVLMDataCollator(packed=True)(rows)
        inputs, _ = _batcher(1, packed=True)(iter([batch]))
        model = _tiny_model()
        bridge = QwenVisionBridge(model)
        images = bridge.parse_images(inputs)
        positions = _vlm_positions(model, inputs["vlm_cp_inputs"], images, inputs["image_grid_thw"])
        for row, group in enumerate(documents):
            offset = row * 128
            for document in group:
                ids = document["input_ids"].unsqueeze(0)
                expected, _ = model.model.get_rope_index(
                    input_ids=ids, mm_token_type_ids=ids.eq(15).long(),
                    image_grid_thw=document.get("image_grid_thw"), attention_mask=torch.ones_like(ids),
                )
                torch.testing.assert_close(positions[..., offset:offset + ids.numel()], expected)
                offset += ids.numel()
            self.assertTrue(positions[..., offset:(row + 1) * 128].eq(0).all())

    def test_native_decoder_cannot_silently_ignore_boundaries(self) -> None:
        """Fail before forward when packed input is paired with native dense attention."""
        rows, _ = self._packed_rows()
        inputs, _ = _batcher(1, packed=True)(iter([QwenVLMDataCollator(packed=True)(rows)]))
        model = _tiny_model()
        install_qwen_vlm_cp_forward(model)
        with self.assertRaisesRegex(ValueError, "GatedGroupedQueryAttention"):
            model(**inputs)

    def test_packed_forward_and_gradients_match_independent_documents(self) -> None:
        """Isolate attention and recurrent states for Dense and MoE image-text packs."""
        for moe in (False, True):
            torch.manual_seed(17)
            model = _tiny_model(moe)
            config = model.config
            config.text_config.num_hidden_layers = 2
            config.text_config.layer_types = ["linear_attention", "full_attention"]
            config.text_config.linear_num_key_heads = 2
            config.text_config.linear_num_value_heads = 2
            config.text_config.linear_key_head_dim = 8
            config.text_config.linear_value_head_dim = 8
            model = type(model)(config).eval()
            layers = model.model.language_model.layers
            layers[0].linear_attn = GatedDeltaNet(module=layers[0].linear_attn, backend="eager")
            layers[1].self_attn = GatedGroupedQueryAttention(module=layers[1].self_attn)
            layers[1].self_attn.attention_interface = _cpu_document_attention
            reference = deepcopy(model)
            install_qwen_vlm_cp_forward(model)
            install_qwen_vlm_cp_forward(reference, cp_enabled=False)
            rows, documents = self._packed_rows()
            packed, loss = _batcher(1, packed=True)(iter([QwenVLMDataCollator(packed=True)(rows)]))
            actual = model(**packed, use_cache=False)
            expected_loss = torch.zeros(())
            for row, group in enumerate(documents):
                offset = row * 128
                for document in group:
                    inputs, document_loss = _batcher(1)(iter([QwenVLMDataCollator()([document])]))
                    expected = reference(**inputs, use_cache=False)
                    length = document["input_ids"].numel()
                    torch.testing.assert_close(actual.logits[:, offset:offset + length],
                                               expected.logits[:, :length], atol=2e-5, rtol=2e-4)
                    expected_loss = expected_loss + expected.loss * document_loss["loss_mask"].sum()
                    offset += length
            expected_loss = expected_loss / loss["loss_mask"].sum()
            torch.testing.assert_close(actual.loss, expected_loss)
            actual.loss.backward()
            expected_loss.backward()
            for (name, parameter), (_, expected_parameter) in zip(
                    model.named_parameters(), reference.named_parameters()):
                torch.testing.assert_close(parameter.grad, expected_parameter.grad, atol=2e-5, rtol=2e-4,
                                           msg=lambda message, name=name: f"{name}: {message}")
            model.zero_grad(set_to_none=True)
            chunked = model(**packed, chunk_loss_targets=loss["shift_labels"], chunk_loss_mask=loss["loss_mask"],
                            chunk_loss_chunk_size=16, chunk_loss_ignore_index=-100)
            chunk_loss = chunked.loss_sum / chunked.valid_token_count
            torch.testing.assert_close(chunk_loss, expected_loss)
            chunk_loss.backward()
            for (name, parameter), (_, expected_parameter) in zip(
                    model.named_parameters(), reference.named_parameters()):
                torch.testing.assert_close(parameter.grad, expected_parameter.grad, atol=2e-5, rtol=2e-4,
                                           msg=lambda message, name=name: f"{name}: {message}")

    def test_padding_must_have_its_own_segment(self) -> None:
        """Reject boundaries which combine a true document with a padding tail."""
        rows, _ = self._packed_rows()
        batch = QwenVLMDataCollator(packed=True)(rows)
        batch["cu_seq_lens"] = torch.tensor([0, 70, 128, 208, 256, 384])
        with self.assertRaisesRegex(ValueError, "padding tail"):
            _batcher(1, packed=True)(iter([batch]))

    def test_image_cannot_cross_a_document_boundary(self) -> None:
        """Reject a document cut through the middle of an image placeholder span."""
        sample = _samples()[0]
        sample["cu_seq_lens"] = torch.tensor([0, 64, 80])
        batch = QwenVLMDataCollator(packed=True)([sample])
        inputs, _ = _batcher(1, packed=True)(iter([batch]))
        model = _tiny_model()
        bridge = QwenVisionBridge(model)
        images = bridge.parse_images(inputs)
        with self.assertRaisesRegex(ValueError, "one conversation"):
            _vlm_positions(model, inputs["vlm_cp_inputs"], images, inputs["image_grid_thw"])
