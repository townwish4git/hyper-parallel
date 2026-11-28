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
"""Complete KPoolSparseAttention family; math and operator selection stay independent."""
from __future__ import annotations

from typing import Any

from torch import nn

from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.models.replacement import module_replacement
from ..pooled_sparse_utils.indexer import validate_sparse_family
from ..pooled_sparse_utils.parallel_layout import sparse_sharding, sparse_parallel_spec


@module_replacement
def KPoolSparseAttention(  # pylint: disable=invalid-name
        *, config: Any = None, module: nn.Module | None = None, layer_idx: int = 0,
        module_fqn: str = '', context: Any = None, mesh: Any = None,
        indexer_loss_coeff: float = 0.0, query_chunk_size: int = 64) -> nn.Module:
    """Construct from config or preserve source parameters; CP selects the local-Q/global-KV AG member."""
    return build_family(KPoolSparseAttention, config=config, module=module, layer_idx=layer_idx, module_fqn=module_fqn,
                        context=context, mesh=mesh, indexer_loss_coeff=indexer_loss_coeff,
                        query_chunk_size=query_chunk_size)


register_module_family(ModuleFamily(
    name='kpool_sparse_attention', baseline=KPoolSparseAttention,
    variants={'local': ('hyper_parallel.components.modules.attention.kpool_sparse_attention.'
                        'kpool_sparse_attention.KPoolSparseAttentionModule'),
              'cp': ('hyper_parallel.components.modules.attention.kpool_sparse_attention.'
                     'cp_kpool_sparse_attention.CPKPoolSparseAttentionModule')},
    default_variant='local', parallel_axis='cp',
    variant_rules=(VariantRule({'parallel': True}, 'cp'),),
    validate=validate_sparse_family, sharding=sparse_sharding, parallel_spec=sparse_parallel_spec,
))
