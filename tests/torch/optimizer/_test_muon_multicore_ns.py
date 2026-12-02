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
"""Single-NPU Muon integration with the HyperMulticore public API."""

from unittest.mock import patch

import torch
import torch_npu

from hyper_multicore import newton_schulz
from hyper_parallel.core.optimizer import get_hyper_optimizer


@torch.no_grad()
def test_muon_multicore_ns() -> None:
    """Check real device dispatch through the public optimizer selector."""
    torch_npu.npu.set_device(0)
    torch.manual_seed(42)
    model = torch.nn.Linear(448, 320, bias=False, dtype=torch.bfloat16, device="npu")
    reference = torch.nn.Linear(448, 320, bias=False, dtype=torch.bfloat16, device="npu")
    reference.weight.copy_(model.weight)
    model.weight.grad = torch.rand_like(model.weight)
    reference.weight.grad = model.weight.grad.clone()
    native = get_hyper_optimizer(reference, [reference.weight], [])
    native.step()
    with patch("hyper_multicore.newton_schulz", wraps=newton_schulz) as fused:
        multicore_optimizer = get_hyper_optimizer(model, [model.weight], [], muon_ns_backend="multicore")
        multicore_optimizer.step()
        fused.assert_called_once()
        assert len(fused.call_args.kwargs["coefficients"]) == 5
    torch.testing.assert_close(model.weight, reference.weight, rtol=0.016, atol=4e-5)
