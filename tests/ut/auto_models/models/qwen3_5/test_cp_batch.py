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
"""Cover Qwen3.6 GDN P2P recipe data preparation on CPU."""
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import TestCase

import torch
import yaml

import hyper_parallel
from hyper_parallel.core.fully_shard.utils import apply_to_tensors
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.models.qwen3_5.cp_batch import GDNCPDataCollator
from hyper_parallel.trainer.config.data import DataLoaderConfig
from hyper_parallel.trainer.config.resolver import resolve_component
from tests.common.mark_utils import arg_mark

_RECIPES = Path(hyper_parallel.__file__).resolve().parent / "models" / "qwen3_6_moe" / "recipes"


def _load_batch_recipe(name: str) -> tuple[DataLoaderConfig, Mapping[str, Any], int]:
    """Resolve the recipe's data pipeline without importing model backends."""
    recipe = yaml.safe_load((_RECIPES / name).read_text(encoding="utf-8"))
    dataloader = resolve_component(recipe["dataloader"], annotation=DataLoaderConfig, path="$.dataloader")
    return dataloader, recipe["dataset"]["data_config"], recipe["training"]["micro_batch_size"]


class TestGDNCPBatch(TestCase):
    """Exercise configured collators and runtime adapters across CP slices."""

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_packed_recipe_preserves_document_boundaries(self) -> None:
        """Feature: Multiple documents in one packed GDN P2P row.
        Description: Prepare two CP slices with a document spanning the CP cut.
        Expectation: Both slices use global document boundaries and document-relative positions.
        """
        dataloader, data_config, _ = _load_batch_recipe("train_online_p2p_kv_allgather.yaml")
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        collate = dataloader.collate_fn.build(mesh_context=mesh, max_seq_len=data_config["max_seq_len"])
        samples = [{"input_ids": torch.arange(length), "labels": torch.arange(1, length + 1)}
                   for length in (65, 60)]
        loader = dataloader.build(dataset=samples, collate_fn=collate, batch_size=2)
        positions = torch.cat((torch.arange(65), torch.arange(60), torch.zeros(1, dtype=torch.long)))

        batch = next(iter(loader))

        self.assertEqual(batch["input_ids"].shape, (1, 126))
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 65, 125, 126])
        self.assertEqual(batch["labels"][0, -1].item(), IGNORE_INDEX)
        for rank in (0, 1):
            with self.subTest(rank=rank):
                context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=2)
                runtime = dataloader.get_batch.build(
                    mesh_context=mesh, device="cpu", tokenizer=None, data_config=data_config,
                    pp_shared_data=False, dataloader_context=context,
                )
                model, loss = runtime(iter((batch,)))
                model = apply_to_tensors(lambda tensor: tensor.clone(), model)
                self.assertEqual(model["input_ids"].shape, (1, 63))
                self.assertEqual(model["cu_seq_lens_q"], (0, 65, 125, 126))
                self.assertEqual(model["cu_seq_lens_k"], model["cu_seq_lens_q"])
                offsets = (0, 63) if rank == 0 else (0, 2, 62, 63)
                self.assertEqual(model["packed_sequence_info"].local_offsets, offsets)
                torch.testing.assert_close(model["position_ids"][0], positions[rank * 63:(rank + 1) * 63])
                self.assertEqual(loss["loss_mask"].sum().item(), 63 - rank)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_unpacked_recipe_keeps_independent_rows(self) -> None:
        """Feature: Multiple rows in an unpacked GDN P2P micro-batch.
        Description: Load variable-length conversations and prepare both CP slices.
        Expectation: Each conversation occupies one row and padding never contributes to loss.
        """
        dataloader, data_config, configured_batch_size = _load_batch_recipe(
            "train_online_p2p_kv_allgather_unpacked.yaml",
        )
        self.assertEqual(configured_batch_size, 2)
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        collate = dataloader.collate_fn.build(mesh_context=mesh, max_seq_len=data_config["max_seq_len"])
        samples = [{"input_ids": torch.arange(length) + offset, "labels": torch.arange(1, length + 1) + offset}
                   for length, offset in ((65, 0), (19, 100))]

        for count in (1, configured_batch_size):
            loader = dataloader.build(dataset=samples[:count], collate_fn=collate, batch_size=count)
            batch = next(iter(loader))
            self.assertEqual(batch["input_ids"].shape, (count, 128))
            self.assertEqual(batch["cu_seq_lens"].tolist(), [row * 128 for row in range(count + 1)])
            for row, sample in enumerate(samples[:count]):
                length = sample["input_ids"].numel()
                torch.testing.assert_close(batch["input_ids"][row, :length], sample["input_ids"])
                self.assertEqual(batch["labels"][row, length:].unique().tolist(), [IGNORE_INDEX])
            for rank in (0, 1):
                with self.subTest(count=count, rank=rank):
                    context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=2)
                    runtime = dataloader.get_batch.build(
                        mesh_context=mesh, device="cpu", tokenizer=None, data_config=data_config,
                        pp_shared_data=False, dataloader_context=context,
                    )
                    model, loss = runtime(iter((batch,)))
                    start = rank * 64
                    positions = torch.arange(start, start + 64).expand(count, -1)
                    torch.testing.assert_close(model["position_ids"], positions)
                    self.assertEqual(model["attention_mask"], {"full_attention": None, "linear_attention": None})
                    self.assertNotIn("packed_sequence_info", model)
                    labels = batch["labels"][:, start:start + 64]
                    torch.testing.assert_close(model["shift_labels"], labels)
                    torch.testing.assert_close(loss["loss_mask"].bool(), labels.ne(IGNORE_INDEX))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_unpacked_collator_rejects_multiple_documents_per_row(self) -> None:
        """Feature: Document isolation in an unpacked GDN P2P batch.
        Description: Submit two documents already packed into one row.
        Expectation: The collator rejects the row before GDN can share its state across documents.
        """
        sample = {"input_ids": torch.arange(4), "labels": torch.arange(4),
                  "cu_seq_lens": torch.tensor([0, 2, 4])}
        with self.assertRaisesRegex(ValueError, "one conversation per batch row"):
            GDNCPDataCollator()([sample])
