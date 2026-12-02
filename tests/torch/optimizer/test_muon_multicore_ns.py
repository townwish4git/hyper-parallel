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
"""Launcher for the optional HyperMulticore Muon backend."""

from importlib.util import find_spec
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@pytest.mark.skipif(find_spec("hyper_multicore") is None, reason="requires HyperMulticore")
@arg_mark(plat_marks=["platform_ascend", "platform_ascend910b"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
def test_muon_multicore_ns() -> None:
    """Compare a fused Muon update against the native NS backend."""
    worker = str(Path(__file__).with_name("_test_muon_multicore_ns.py"))
    with patch.dict(os.environ, {"CLOSE_MATMUL_K_SHIFT": "1", "TASK_QUEUE_ENABLE": "1"}):
        torchrun_case(worker, "test_muon_multicore_ns", num_proc=1)
