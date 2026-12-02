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
"""Compatibility entry point for the HyperMulticore symmetric GEMM."""
from collections.abc import Callable
from importlib import import_module

import torch


def ascendc_symmetric_gemm_out() -> Callable[..., torch.Tensor]:
    """Return the forward-only HyperMulticore symmetric matrix product."""
    return import_module("hyper_multicore.torch.ops").symmetric_gemm_out
