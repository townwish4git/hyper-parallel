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
"""Document isolation and valid-query weights shared by QSA and KPool."""
from __future__ import annotations

from typing import Any

import torch


def _physical_documents(batch, length, actual_seq_len, document_lengths):
    """Validate physical coverage before iterating each document's valid prefix."""
    if batch < 1 or length < 1:
        raise ValueError("pooled indexer requires nonempty batch and sequence dimensions")
    ends = tuple((i + 1) * length for i in range(batch)) if actual_seq_len is None else actual_seq_len
    if not isinstance(ends, (tuple, list)) or not ends or ends[-1] != batch * length:
        raise ValueError("actual_seq_len must contain cumulative ends covering B*S tokens")
    valid_lengths = None if document_lengths is None else _host_values(document_lengths)
    if valid_lengths is not None and len(valid_lengths) != len(ends):
        raise ValueError('document_lengths must contain one valid prefix length per physical document')
    return ends, valid_lengths


def document_ranges(
    batch: int, length: int, actual_seq_len: tuple[int, ...] | None,
    document_lengths: tuple[int, ...] | None = None,
) -> list[tuple[int, int, int]]:
    """Return valid document spans within physical packed slots.

    ``actual_seq_len`` covers B*S physical tokens; optional ``document_lengths``
    gives the valid prefix length of each slot. Right padding is excluded before
    pooling, routing and KL. Empty slots are allowed and never launch a kernel.
    """
    ends, valid_lengths = _physical_documents(batch, length, actual_seq_len, document_lengths)
    start, ranges = 0, []
    for index, end in enumerate(ends):
        if isinstance(end, bool) or not isinstance(end, int) or end <= start:
            raise ValueError("packed cumulative ends must be strictly increasing integers")
        if start // length != (end - 1) // length:
            raise ValueError("a packed document cannot cross a batch boundary")
        valid = end-start if valid_lengths is None else valid_lengths[index]
        if valid < 0 or valid > end-start:
            raise ValueError('document_lengths must be between zero and the corresponding physical slot length')
        if valid:
            ranges.append((start // length, start % length, start % length + valid))
        start = end
    return ranges


def _host_values(values: Any) -> tuple[int, ...]:
    """Read validated host metadata without a device-to-host copy."""
    if isinstance(values, torch.Tensor):
        if values.device.type != 'cpu' or values.ndim != 1 or values.dtype not in (torch.int32, torch.int64):
            raise ValueError('packed lengths must be a host integer vector; prepare it once before model forward')
        values = values.tolist()
    if not isinstance(values, (tuple, list)) or any(isinstance(v, bool) or not isinstance(v, int) for v in values):
        raise ValueError('packed lengths must contain integers')
    return tuple(values)


def packed_lengths(actual_seq_len: tuple[int, ...] | None,
                   cu_seq_lens: torch.Tensor | tuple[int, ...] | None) -> tuple[int, ...] | None:
    """Normalize host document endpoints; avoid a device synchronization in every layer."""

    ends = None if actual_seq_len is None else _host_values(actual_seq_len)
    if cu_seq_lens is not None:
        offsets = _host_values(cu_seq_lens)
        if len(offsets) < 2 or offsets[0] != 0:
            raise ValueError('cu_seq_lens must start at zero and contain document endpoints')
        if ends is not None and ends != offsets[1:]:
            raise ValueError('actual_seq_len and cu_seq_lens disagree')
        ends = offsets[1:]
    return ends


def document_loss_weights(ranges: list[tuple[int, int, int]], pool_size: int) -> list[float]:
    """Weight per-document KL means by valid queries, not by document count."""
    counts = [max(0, end-start-pool_size+1) for _, start, end in ranges]
    total = max(sum(counts), 1)
    return [count/total for count in counts]
