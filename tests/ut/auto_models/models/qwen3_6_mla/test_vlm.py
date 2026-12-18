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
"""Check shared VLM recipes retain exact remote-class matching."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf

from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.qwen3_5_moe.adapter import model_setup, vlm
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.models.replacement import ModuleReplacementSpec, compile_module_replacements, module_replacement
from tests.common.mark_utils import arg_mark


@module_replacement
def _identity_factory(*, module, module_fqn, context):
    """Expose replacement matching independently of accelerator kernels."""
    del module_fqn, context
    return module


class TestSharedVLMSetup(unittest.TestCase):
    """Keep native recipes unchanged and adapt only the declared MLA family."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_youzhiv2_rotary_buffers_survive_materialization(self) -> None:
        """Feature: YouZhiV2 text and vision RoPE.

        Description: Reproduce the checkpoint class names with compatible HF rotary implementations.
        Expectation: Rebuilding empty storage restores the native frequencies without adding checkpoint keys.
        """
        text = type("YouZhiV2TextRotaryEmbedding", (hf.Qwen3_5MoeTextRotaryEmbedding,), {})
        vision = type("YouZhiV2VisionRotaryEmbedding", (hf.Qwen3_5MoeVisionRotaryEmbedding,), {})
        config = hf.Qwen3_5MoeTextConfig(head_dim=128)
        reference = nn.ModuleList([text(config), vision(32, 20000.0)])
        with torch.device("meta"):
            model = nn.ModuleList([text(config), vision(32, 20000.0)])
        get_model_adapter("youzhi_v2").materialization(model)
        model.to_empty(device="cpu")
        for buffer in model.buffers():
            buffer.fill_(float("nan"))
        rebuild_materialized_state(model, MaterializationContext(reason="checkpoint_load", device=torch.device("cpu")))
        self.assertEqual(model.state_dict(), {})
        for name, expected in reference.named_buffers():
            torch.testing.assert_close(model.get_buffer(name), expected, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_native_model_keeps_original_rules(self):
        """Feature: Native VLM setup preservation.

        Description: Prepare a native Qwen config with remote code enabled.
        Expectation: No reference model is built and existing rules are unchanged.
        """
        rules = (object(),)
        setup = SimpleNamespace(module_replacements=rules, plan_overrides={})
        with patch.object(model_setup.AutoConfig, "from_pretrained", return_value=SimpleNamespace(
                architectures=["Qwen3_5MoeForConditionalGeneration"])), patch.object(
                vlm.AutoModelForImageTextToText, "from_config") as build:
            model_setup.prepare_remote_model_setup(
                "local-model", setup, {"trust_remote_code": True},
                auto_model_class=vlm.AutoModelForImageTextToText,
            )
        self.assertIs(setup.module_replacements, rules)
        build.assert_not_called()
        self.assertEqual(setup.plan_overrides, {})

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_remote_rules_match_without_weakening_type_checks(self):
        """Feature: Remote MLA replacement matching.

        Description: Resolve the checkpoint class and retain explicit vision overrides.
        Expectation: Exact-type checks reject unrelated modules.
        """
        native = type("Qwen3_5MoeGatedDeltaNet", (nn.Module,), {
            "__module__": "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"})
        remote = type("Qwen3_5MoeGatedDeltaNet", (nn.Module,), {"__module__": "remote_checkpoint"})
        reference = nn.Module()
        reference.model = nn.Module()
        reference.model.visual = nn.Linear(2, 2)
        reference.model.linear_attn = remote()
        rule = ModuleReplacementSpec(("model.linear_attn",), _identity_factory, native, True)
        custom_visual = object()
        setup = SimpleNamespace(module_replacements=(rule,), plan_overrides={"model.visual": custom_visual})
        with patch.object(model_setup.AutoConfig, "from_pretrained", return_value=SimpleNamespace(
                architectures=["Qwen3_6MLAForConditionalGeneration"])), patch.object(
                vlm.AutoModelForImageTextToText, "from_config", return_value=reference):
            model_setup.prepare_remote_model_setup(
                "local-model", setup, {"trust_remote_code": True},
                auto_model_class=vlm.AutoModelForImageTextToText,
            )
        resolved = setup.module_replacements[0]
        self.assertIs(resolved.module_type, remote)
        self.assertTrue(resolved.exact_type)
        self.assertIs(setup.plan_overrides["model.visual"], custom_visual)
        self.assertEqual(len(compile_module_replacements(reference, setup.module_replacements).targets), 1)
        reference.model.linear_attn = nn.Linear(2, 2)
        with self.assertRaisesRegex(TypeError, "expected exact Qwen3_5MoeGatedDeltaNet"):
            compile_module_replacements(reference, setup.module_replacements)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_youzhiv2_reuses_mla_and_resolves_exact_types(self):
        """Feature: YouZhiV2 shared recipe.

        Description: Resolve a trusted checkpoint using Qwen replacement and FSDP names.
        Expectation: Preserve exact matching and leave ownership of the vision tower to the planner.
        """
        adapter = get_model_adapter("youzhi_v2")
        self.assertIs(adapter, get_model_adapter("YouZhiV2ForConditionalGeneration"))
        self.assertIs(adapter.loss, get_model_adapter("Qwen3_6MLAForConditionalGeneration").loss)
        config = SimpleNamespace(model_type=adapter.model_type, architectures=[adapter.architecture])
        reference = nn.Module()
        reference.model = nn.Module()
        reference.model.visual = nn.Linear(2, 2)
        rules = []
        for name, suffix in (("linear_attn", "GatedDeltaNet"), ("experts", "Experts")):
            native = type("Qwen3_5Moe" + suffix, (nn.Module,), {
                "__module__": "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"})
            setattr(reference.model, name, type("YouZhiV2" + suffix, (nn.Module,), {})())
            rules.append(ModuleReplacementSpec((f"model.{name}",), _identity_factory, native, True))
        strategy = FSDP2Config(wrapper_class=["Qwen3_5MoeDecoderLayer", "Embedding", "Qwen3_5MoeVisionBlock"])
        setup = SimpleNamespace(strategy_config=strategy, module_replacements=rules, plan_overrides={})
        with patch.object(model_setup.AutoConfig, "from_pretrained", return_value=config), patch.object(
                vlm.AutoModelForImageTextToText, "from_config", return_value=reference):
            model_setup.prepare_remote_model_setup(
                "local-model", setup, {"trust_remote_code": True}, auto_model_class=vlm.AutoModelForImageTextToText,
            )
        self.assertEqual(
            setup.strategy_config.wrapper_class, ["YouZhiV2DecoderLayer", "Embedding", "YouZhiV2VisionBlock"],
        )
        self.assertEqual(strategy.wrapper_class[0], "Qwen3_5MoeDecoderLayer")
        self.assertEqual(setup.plan_overrides, {})
        self.assertEqual(len(compile_module_replacements(reference, setup.module_replacements).targets), 2)
        reference.model.experts = nn.Linear(2, 2)
        with self.assertRaisesRegex(TypeError, "expected exact YouZhiV2Experts"):
            compile_module_replacements(reference, setup.module_replacements)
