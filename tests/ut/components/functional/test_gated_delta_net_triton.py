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
"""Check GDN state-summary launch geometry without a device compiler."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import torch

import hyper_parallel
from tests.common.mark_utils import arg_mark


def _identity(function):
    """Keep eager wrappers callable with CPU tensors in this launch test."""
    return function


def _load_adapter(forward_kernel, backward_kernel):
    """Load the installed Triton adapter with its optional device kernels stubbed."""
    qualified_name = "hyper_parallel.components.functional"
    source = Path(hyper_parallel.__file__).resolve().parent / "components" / "functional" / "gated_delta_net_triton.py"
    spec = importlib.util.spec_from_file_location(f"{qualified_name}.gdn_summary_test_adapter", source)
    module = importlib.util.module_from_spec(spec)
    kernel_package = f"{qualified_name}._triton.gated_delta_net"
    dependencies = {f"{kernel_package}.{name}": Mock() for name in
                    ("chunk_delta_h", "chunk_o", "chunk_scaled_dot_kkt", "cumsum", "solve_tril", "wy_fast")}
    dependencies.update({
        "triton": SimpleNamespace(cdiv=lambda size, tile: (size + tile - 1) // tile),
        f"{kernel_package}.state_summary": SimpleNamespace(
            gdn_packed_state_summary_kernel=forward_kernel, gdn_state_grad_ext_kernel=backward_kernel,
        ),
        f"{kernel_package}.utils": SimpleNamespace(
            autocast_custom_bwd=_identity, autocast_custom_fwd=_identity, input_guard=_identity,
        ),
    })
    with patch.dict(sys.modules, dependencies), patch.object(torch.compiler, "disable", _identity):
        spec.loader.exec_module(module)
    return module


class TestGDNStateSummaryLaunch(TestCase):
    """Keep output tile selection consistent across both communication directions."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_state_summary_tiles_cover_all_value_and_transition_columns(self) -> None:
        """Feature: Architecture-specific GDN state-summary tiles.
        Description: Invoke forward and gradient launch adapters with simulated A2 and A3 devices.
        Expectation: The launch grid covers every output column and preserves batch-head indexing.
        """
        states = torch.zeros((2, 65, 4, 128), dtype=torch.bfloat16)
        decay = torch.zeros(states.shape[:-1])
        for soc, width in (("Ascend910B3", 64), ("Ascend910_9391", 128)):
            with self.subTest(soc=soc):
                forward_kernel, backward_kernel = MagicMock(), MagicMock()
                adapter = _load_adapter(forward_kernel, backward_kernel)
                npu = SimpleNamespace(get_device_name=Mock(return_value=soc))
                with patch.object(torch, "npu", npu, create=True):
                    state, transition = adapter.chunk_gated_delta_rule_state_summary_fwd(
                        states, states, states, decay,
                    )
                    gradient = adapter.chunk_gated_delta_rule_state_gradient_summary_bwd(
                        states, states, states, decay, states, states, 0.125,
                    )

                forward_kernel.__getitem__.assert_called_once_with((256 // width, 8))
                backward_kernel.__getitem__.assert_called_once_with((128 // width, 8))
                for kernel in (forward_kernel, backward_kernel):
                    options = kernel.__getitem__.return_value.call_args.kwargs
                    self.assertEqual((options["BV"], options["BT"], options["NT"]), (width, 64, 2))
                self.assertEqual(tuple(state.shape), (2, 4, 128, 128))
                self.assertEqual(transition.shape, state.shape)
                self.assertEqual(gradient.shape, state.shape)
                npu.get_device_name.assert_called_once_with(states.device)
