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
"""Unit tests for the encoder-parallel vision attention invariant."""

import unittest

from torch import nn
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionAttention

from hyper_parallel.models.glm5_next.adapter.distributed.encoder_parallel import (
    Glm5NextEncoderParallelAttention,
)
from hyper_parallel.models.glm5_next.adapter.replacements import GlmVisionAttention
from hyper_parallel.models.glm5_next.adapter.validation import _vision_attention_consistency
from tests.common.mark_utils import arg_mark


def _config() -> Glm5NextVisionConfig:
    return Glm5NextVisionConfig(depth=1, hidden_size=16, num_heads=2, intermediate_size=32)


def _attention(kind: str, config: Glm5NextVisionConfig) -> nn.Module:
    source = Glm5NextVisionAttention(config)
    if kind == "trunk":
        return GlmVisionAttention(source)
    if kind == "encoder":
        return Glm5NextEncoderParallelAttention.from_source(source, module_fqn="model.visual.blocks.0.attn")
    raise ValueError(kind)


def _tree(kinds: list[str]) -> nn.Module:
    config = _config()
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = nn.Module()
    model.model.visual.blocks = nn.ModuleList()
    for index, kind in enumerate(kinds):
        block = nn.Module()
        setattr(block, "attn", _attention(kind, config))
        model.model.visual.blocks.append(block)
    return model


class TestVisionAttentionConsistency(unittest.TestCase):
    """The invariant must accept all-trunk and all-encoder states only."""

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_trunk_tower_passes(self):
        """A trunk tower keeps the default recipe valid.

        Feature: Default recipe.
        Description: Every visual block uses the fused trunk attention.
        Expectation: The invariant reports no failure.
        """
        self.assertIsNone(_vision_attention_consistency(_tree(["trunk", "trunk"]), None))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_encoder_tower_passes(self):
        """A fully replaced tower is the encoder-parallel shape.

        Feature: Encoder-parallel recipe.
        Description: Every visual block uses the adapter attention.
        Expectation: The invariant reports no failure.
        """
        self.assertIsNone(_vision_attention_consistency(_tree(["encoder", "encoder"]), None))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_partial_replacement_fails(self):
        """A half-replaced tower must fail loudly.

        Feature: Partial replacement.
        Description: One block keeps the trunk attention, one uses the adapter.
        Expectation: The failure lists both sets.
        """
        finding = _vision_attention_consistency(_tree(["encoder", "trunk"]), None)
        self.assertIsNotNone(finding)
        self.assertEqual(finding["encoder_parallel"], ["model.visual.blocks.0.attn"])
        self.assertEqual(finding["remaining"], ["model.visual.blocks.1.attn"])


if __name__ == "__main__":
    unittest.main()
