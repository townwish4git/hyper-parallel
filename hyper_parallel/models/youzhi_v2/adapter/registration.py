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
"""Reuse Qwen MLA training providers for the checkpoint-owned YouZhiV2 VLM."""

from dataclasses import replace

from hyper_parallel.models.qwen3_6_mla.adapter.registration import QWEN3_6_MLA_VLM_ADAPTER_SPEC
from hyper_parallel.models.registry import register_model_adapter

register_model_adapter(replace(
    QWEN3_6_MLA_VLM_ADAPTER_SPEC,
    architecture="YouZhiV2ForConditionalGeneration",
    model_type="youzhi_v2",
))
