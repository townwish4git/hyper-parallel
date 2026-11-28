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
"""Pooled routing boundaries and separately differentiable indexer training."""
import unittest
from types import SimpleNamespace

import torch

from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.modules import KPoolIndexer, QSAIndexer, QwenSparseAttention, KPoolSparseAttention
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.modules.attention.qwen_sparse_attention.indexer_kl_loss import qsa_indexer_kl_loss
from hyper_parallel.components.modules.attention.kpool_sparse_attention.indexer_kl_loss import kpool_indexer_kl_loss
from hyper_parallel.components.modules.attention.pooled_sparse_utils.indexer_kl_loss import block_indexer_kl
from hyper_parallel.components.modules.attention.pooled_sparse_utils.indexer import block_scores
from hyper_parallel.components.modules.attention.pooled_sparse_utils.document_layout import document_ranges
from hyper_parallel.components.ops import ops, block_sparse_attention, block_sparse_mla, pooled_indexer_kl, rope
from hyper_parallel.components.modules.attention.pooled_sparse_utils.indexer_kl_loss import sparse_block_teacher
from hyper_parallel.components.ops.impl.pooled_indexer_kl import cann_rejection
from hyper_parallel.models._transformers.pooled_sparse_runtime import PooledSparseRuntime
from hyper_parallel.models._transformers.pooled_sparse_training import PooledSparseCausalLMLoss
from hyper_parallel.data.batching.runtime_input import RuntimeInputContext
from hyper_parallel.components.ops.sparse_sequence import SparseSequenceLayout
from hyper_parallel.components.modules.attention.pooled_sparse_utils.cp_layout import SparseCPPartition
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


def _config():
    return SimpleNamespace(hidden_size=16, q_lora_rank=8, index_n_heads=4, index_head_dim=8,
                           index_topk=4, index_kpool=4, qk_rope_head_dim=0, index_kpool_always_select_tail=True,
                           indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
                           indexer_compress_ratio=4, rms_norm_eps=1e-6)



class TestPooledIndexer(unittest.TestCase):
    """No cross-document route; forced tails; independent score gradients and zero rows."""

    def setUp(self) -> None:
        """Use native kernels for portable module checks."""
        self.previous = ops.get_backends()
        ops.set_backends({"rope": "native", "rms_norm": "native"})

    def tearDown(self) -> None:
        """Restore backend choices for other tests."""
        ops.set_backends(self.previous)

    def test_trainer_runtime_boundary_contract(self):
        runtime = PooledSparseRuntime()
        context = RuntimeInputContext((2, 8), {"tp": 0, "cp": 0}, {"tp": 1, "cp": 1},
                                      {"attention_mode": "compressed"})
        batch = {"cu_seq_lens": torch.tensor([0, 3, 8, 16], dtype=torch.int32)}
        result = runtime.build_runtime_inputs(batch=batch, context=context)
        self.assertEqual(result, {"actual_seq_len": (3, 8, 16)})
        self.assertNotIn("attention_mask", result)
        for boundaries in ([0, 9, 16], [0, 8, 15]):
            with self.assertRaises(ValueError):
                runtime.build_runtime_inputs(batch={"cu_seq_lens": boundaries}, context=context)
        context = RuntimeInputContext((1, 8), {"tp": 0, "cp": 0}, {"tp": 1, "cp": 2},
                                      {"attention_mode": "compressed"})
        self.assertEqual(runtime.build_runtime_inputs(batch=batch, context=context), result)
        context = RuntimeInputContext((1, 8), {"tp": 0, "cp": 0}, {"tp": 2, "cp": 1},
                                      {"attention_mode": "compressed"})
        with self.assertRaisesRegex(ValueError, "TP=1"):
            runtime.build_runtime_inputs(batch=batch, context=context)

    def test_trainer_loss_mask_and_empty_supervision(self):
        """HF CE counts the same aligned mask as Trainer and has a finite empty branch."""
        criterion = PooledSparseCausalLMLoss()
        targets = torch.tensor([[1, 2, -100]])
        inputs = criterion.prepare_model_inputs({}, {"shift_labels": targets, "loss_mask": torch.tensor([[1, 0, 1]])})
        self.assertEqual(inputs["num_items_in_batch"].item(), 1)
        self.assertEqual(inputs["shift_labels"].tolist(), [[1, -100, -100]])
        self.assertEqual(targets.tolist(), [[1, 2, -100]])
        logits = torch.randn(1, 3, 4, requires_grad=True)
        empty = criterion.prepare_model_inputs({}, {"shift_labels": targets, "loss_mask": torch.zeros_like(targets)})
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), empty["shift_labels"].flatten(),
                                                 reduction="sum") / empty["num_items_in_batch"]
        criterion(model_output=SimpleNamespace(loss=loss), labels=targets,
                  valid_token_count=torch.tensor(0)).backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(logits.grad.abs().max().item(), 0)

    def test_packed_matches_separate_documents(self):
        generator = torch.Generator().manual_seed(81)
        x = torch.randn(2, 13, 16, generator=generator)
        latent = torch.randn(2, 13, 8, generator=generator)
        angle = torch.randn(2, 13, 2, generator=generator).repeat(1, 1, 2)
        positions = (angle.cos(), angle.sin())
        for module in (KPoolIndexer(config=_config()), QSAIndexer(config=_config())):
            is_glm = isinstance(module, KPoolIndexer)
            extra = latent if is_glm else positions
            route = module(x, extra, actual_seq_len=(3, 8, 13, 17, 26), query_chunk_size=3)
            for b, start, end in ((0, 0, 3), (0, 3, 8), (0, 8, 13), (1, 0, 4), (1, 4, 13)):
                subextra = latent[b:b+1, start:end] if is_glm else tuple(v[b:b+1, start:end] for v in positions)
                reference = module(x[b:b+1, start:end], subextra)[0]
                reference = torch.where(reference >= 0, reference + start, reference)
                torch.testing.assert_close(route[b, start:end], reference)
                for row in range(start, end):
                    selected = route[b, row][route[b, row] >= 0].tolist()
                    self.assertEqual(len(selected), len(set(selected)))
                    self.assertTrue(all(start <= token <= row for token in selected))
                    tail_start = start + ((row - start + 1) // 4) * 4
                    self.assertTrue(set(range(tail_start, row + 1)).issubset(selected))

    def test_indexer_kl_trains_parameters_not_backbone(self):
        generator = torch.Generator().manual_seed(82)
        for module in (KPoolIndexer(config=_config()), QSAIndexer(config=_config())):
            x = torch.randn(1, 13, 16, generator=generator, requires_grad=True)
            latent = torch.randn(1, 13, 8, generator=generator, requires_grad=True)
            if isinstance(module, KPoolIndexer):
                q, k, gate, weight = module.project(x, latent)
                pooled = module.pool(k[0], gate[0])
                weights = weight[0]
            else:
                angles = torch.randn(1, 13, 4, generator=generator)
                positions = (angles.cos(), angles.sin())
                query_key = module.project(x, positions)
                self.assertEqual(len(query_key), 2)
                q, k = query_key[:2]
                pooled = module.pool(k[0], tuple(v[0] for v in positions))
                weights = None
            logits = block_scores(q[0], pooled, weights)
            valid = (torch.arange(3)[None, :] + 1) * 4 <= torch.arange(1, 14)[:, None]
            teacher = torch.rand(logits.shape, generator=generator, requires_grad=True)
            loss = block_indexer_kl(logits, teacher, valid)
            self.assertTrue(torch.isfinite(loss).all())
            torch.testing.assert_close(loss[:3], torch.zeros(3))
            loss.sum().backward()
            self.assertIsNone(x.grad)
            self.assertIsNone(latent.grad)
            self.assertIsNone(teacher.grad)
            for name, parameter in module.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_kl_gradient_and_teacher_isolation(self):
        logits = torch.tensor([[0.2, -0.1, 1.1], [0.2, 1.2, 4.0]], requires_grad=True)
        teacher = torch.tensor([[1., 3., 2.], [0., 0., 0.]], requires_grad=True)
        valid = torch.tensor([[True, True, False], [False, False, False]])
        block_indexer_kl(logits, teacher, valid).sum().backward()
        expected = torch.zeros_like(logits)
        expected[0, :2] = logits.detach()[0, :2].softmax(-1) - torch.tensor([0.25, 0.75])
        torch.testing.assert_close(logits.grad, expected)
        self.assertIsNone(teacher.grad)

    def test_packed_causal_prefix_contract(self):
        """Query offsets, pooled bank offsets and padding retain document ownership."""
        layout = SparseSequenceLayout((4, 3), (9, 6))
        self.assertEqual(layout.query_positions('cpu').tolist(), [5, 6, 7, 8, 3, 4, 5])
        self.assertEqual(layout.pool_token_indices(4, 'cpu').tolist(),
                         [[0, 1, 2, 3], [4, 5, 6, 7], [9, 10, 11, 12]])
        self.assertEqual(layout.query_key_starts('cpu', 4).tolist(), [0, 0, 0, 0, 2, 2, 2])
        self.assertEqual(layout.valid_query_count(4), 7)
        context = SimpleNamespace(size=2, rank=1)
        partition = SparseCPPartition.build(2, 5, context, (3, 10, 20), (3, 7, 3), 4, torch.device('cpu'))
        self.assertEqual(partition.layout.query_offsets, (2,))
        self.assertEqual(partition.query_rows.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(partition.key_rows.tolist(), list(range(3, 10)))
        empty = SparseCPPartition.build(2, 5, context, (3, 10, 20), (3, 1, 3), 4, torch.device('cpu'))
        hidden = torch.full((2, 5, 4), float('nan'), requires_grad=True)
        cleaned = empty.local_input(hidden)
        torch.testing.assert_close(cleaned, torch.zeros_like(cleaned))
        cleaned.sum().backward()
        torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
        with self.assertRaisesRegex(ValueError, 'cover'):
            SparseSequenceLayout((5,), (3,))


class TestPooledSparseTraining(unittest.TestCase):
    """Exercise actual sparse routing, forced tails and teacher gradient isolation."""

    def test_native_operator_contracts(self) -> None:
        """Cover routing, independent/shared KV and KL with the common formula oracles."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for family in ("pooled_indexer", "block_sparse_attention", "pooled_indexer_kl"):
                for case in precision_cases(family, dtype):
                    with self.subTest(family=family, variant=case.variant, dtype=dtype):
                        check_case(case)

    @staticmethod
    def _sparse_routes(batch, length, pool):
        """Build sparse block IDs and their independent dense token mask."""
        ids = torch.full((batch, length, 2), -1, dtype=torch.int32)
        allowed = torch.zeros(batch, length, length, dtype=torch.bool)
        for b in range(batch):
            for row in range(length):
                complete = (row + 1) // pool
                if complete:
                    for slot in range(min(complete, 2)):
                        selected = (complete-1+b-slot) % complete
                        ids[b, row, slot] = selected
                        allowed[b, row, selected*pool:(selected+1)*pool] = True
                allowed[b, row, complete*pool:row+1] = True
        return ids, allowed

    def test_sparse_teacher_and_gradients_match_independent_formula(self):
        torch.manual_seed(194)
        batch, length, heads, kv_heads, dim, pool = 2, 13, 4, 2, 8, 4
        ids, allowed = self._sparse_routes(batch, length, pool)
        values = [torch.randn(batch, length, h, dim) for h in (heads, kv_heads, kv_heads)]
        actual_inputs = [x.clone().requires_grad_() for x in values]
        reference_inputs = [x.clone().requires_grad_() for x in values]
        previous = ops.get_backends()
        try:
            ops.set_backends({"block_sparse_attention": "native", "pooled_indexer_kl": "native"})
            output, lse = block_sparse_attention(*actual_inputs, ids, block_size=pool, scale=dim**-0.5,
                                                 query_chunk_size=3)
            q, k, v = reference_inputs
            k, v = (x.repeat_interleave(heads//kv_heads, dim=2).transpose(1, 2) for x in (k, v))
            scores = (q.transpose(1, 2) @ k.transpose(-1, -2)) * dim**-0.5
            scores = scores.masked_fill(~allowed[:, None], float("-inf"))
            probs = scores.softmax(-1)
            expected = (probs @ v).transpose(1, 2)
            upstream = torch.randn_like(output)
            output.backward(upstream)
            expected.backward(upstream)
            torch.testing.assert_close(output, expected)
            for actual, reference in zip(actual_inputs, reference_inputs):
                torch.testing.assert_close(actual.grad, reference.grad)
            teacher = sparse_block_teacher(q, reference_inputs[1], lse, ids,
                                            pool_size=pool, scale=dim**-0.5, query_chunk_size=3)
            self.assertFalse(teacher.requires_grad)
            self.assertFalse(lse.requires_grad)
            self.assertTrue(torch.equal(teacher[:, :pool-1], torch.zeros_like(teacher[:, :pool-1])))
            torch.testing.assert_close(teacher[:, pool-1:].sum(-1), torch.ones(batch, length-pool+1))
            mass = probs.detach().mean(1)[..., :length//pool*pool].unflatten(-1, (-1, pool)).sum(-1)
            expected_teacher = mass.gather(-1, ids.clamp_min(0).long()).masked_fill(ids < 0, 0)
            expected_teacher /= expected_teacher.sum(-1, keepdim=True).clamp_min(1e-20)
            torch.testing.assert_close(teacher, expected_teacher)
            # Independent row-wise student oracle also covers empty and one-class rows.
            iq = torch.randn(batch, length, 4, 8, requires_grad=True)
            ik = torch.randn(batch, length//pool, 8, requires_grad=True)
            iw = torch.randn(batch, length, 4, requires_grad=True)
            target = teacher.clone().requires_grad_()
            loss = pooled_indexer_kl(iq, ik, iw, ids, target, pool_size=pool, query_chunk_size=3)
            references = [t.detach().clone().requires_grad_() for t in (iq, ik, iw)]
            expected_loss = references[0].sum()*0 + references[1].sum()*0 + references[2].sum()*0
            for b in range(batch):
                for row in range(length):
                    valid = ids[b, row] >= 0
                    if valid.any():
                        selected = references[1][b, ids[b, row, valid].long()]
                        scores = (references[0][b, row] @ selected.T * 8**-0.5).relu()
                        scores = (scores * references[2][b, row, :, None]).sum(0)
                        target_row = expected_teacher[b, row, valid]
                        expected_loss += (target_row * (target_row.log() - scores.log_softmax(-1))).sum()
            loss.backward()
            expected_loss.backward()
            torch.testing.assert_close(loss, expected_loss)
            self.assertIsNone(target.grad)
            for actual, reference in zip((iq, ik, iw), references):
                torch.testing.assert_close(actual.grad, reference.grad)
            # Master preserves the exact sparse capacity instead of padding the budget.
            qi = torch.empty(batch, length, 4, 128, dtype=torch.bfloat16)
            ki = torch.empty(batch, length//pool, 128, dtype=torch.bfloat16)
            self.assertIsNone(cann_rejection(qi, ki, ids, pool))
            oversized = torch.empty(batch, length, 8193, dtype=torch.int32)
            self.assertIn("at most 8192", cann_rejection(qi, ki, oversized, pool))
            dense_ids = torch.empty(batch, length, length//pool, dtype=torch.int32)
            self.assertIsNone(cann_rejection(qi, ki, dense_ids, pool))
        finally:
            ops.set_backends(previous)


class TestCompletePooledAttention(unittest.TestCase):
    """Complete-module math, construction and auxiliary-gradient scaling contracts."""

    def setUp(self) -> None:
        """Select portable eager operations for module comparisons."""
        self.previous = ops.get_backends()
        ops.set_backends(dict.fromkeys(('rope', 'rms_norm', 'pooled_indexer',
                                        'block_sparse_attention', 'pooled_indexer_kl'), 'native'))
        torch.manual_seed(91)

    def tearDown(self) -> None:
        """Restore the previous process-wide operator configuration."""
        ops.set_backends(self.previous)

    @staticmethod
    def config() -> SimpleNamespace:
        """Keep a small common model with two selectable complete blocks."""
        config = _config()
        config.index_topk = config.indexer_budget = 8
        config.num_attention_heads, config.num_key_value_heads, config.head_dim = 4, 2, 8
        config.qk_nope_head_dim, config.kv_lora_rank, config.v_head_dim = 8, 16, 8
        config.attention_dropout, config.attention_bias, config.initializer_range = 0.0, False, 0.02
        return config

    @staticmethod
    def positions(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Create partial RoPE inputs matching the batch and token dimensions."""
        angles = torch.arange(x.shape[1], device=x.device).float()[:, None] * torch.tensor([0.1, 0.2])
        angles = angles.repeat(1, 2).unsqueeze(0).expand(x.shape[0], -1, -1)
        return angles.cos(), angles.sin()

    def test_dense_oracle_and_parameter_identity(self):
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            with self.subTest(family=factory.__name__):
                model = factory(config=self.config(), query_chunk_size=3)
                adopted = factory(module=model)
                self.assertEqual(list(model.state_dict()), list(adopted.state_dict()))
                for name, parameter in model.named_parameters():
                    self.assertIs(parameter, dict(adopted.named_parameters())[name], name)
                reference = factory(config=self.config(), indexer_loss_coeff=model.indexer_loss_coeff,
                                    query_chunk_size=3)
                reference.load_state_dict(model.state_dict())
                x = torch.randn(2, 13, 16, requires_grad=True)
                other = x.detach().clone().requires_grad_()
                is_qsa = factory is QwenSparseAttention
                positions = self.positions(x)
                result = model(x, positions)[0] if is_qsa else model(x)[0]
                with torch.no_grad():
                    state = (reference.prepare_attention_inputs(other, positions) if is_qsa
                             else reference.prepare_attention_inputs(other))[-1]
                if is_qsa:
                    q, gate = reference.q_proj(other).reshape(2, 13, 4, 16).chunk(2, -1)
                    key = reference.k_proj(other).reshape(2, 13, 2, 8)
                    q = rope(reference.q_norm(q), positions[0].unsqueeze(2), positions[1].unsqueeze(2))
                    key = rope(reference.k_norm(key), positions[0].unsqueeze(2), positions[1].unsqueeze(2))
                    value = reference.v_proj(other).reshape(2, 13, 2, 8)
                    key, value = key.repeat_interleave(2, 2), value.repeat_interleave(2, 2)
                else:
                    q = reference.q_b_proj(reference.q_a_layernorm(reference.q_a_proj(other))).reshape(2, 13, 4, 8)
                    bank = reference.kv_a_layernorm(reference.kv_a_proj_with_mqa(other))
                    key, value = reference.kv_b_proj(bank).reshape(2, 13, 4, 16).chunk(2, -1)
                pool = reference.indexer.pool_size
                tokens = torch.arange(13)
                blocks = tokens // pool
                selected = (state.indices[..., None] == blocks).any(-2)
                rows = torch.arange(1, 14)
                selected |= blocks[None, None] == (rows // pool)[None, :, None]
                selected &= tokens[None, None] < rows[None, :, None]
                scores = torch.einsum('bqhd,bkhd->bhqk', q, key) * reference.scaling
                probability = scores.masked_fill(~selected[:, None], float('-inf')).softmax(-1)
                expected = torch.einsum('bhqk,bkhd->bqhd', probability, value)
                if is_qsa:
                    expected = expected * gate.sigmoid()
                expected = reference.o_proj(expected.flatten(-2))
                torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-6)
                upstream = torch.randn_like(result)
                result.backward(upstream)
                expected.backward(upstream)
                torch.testing.assert_close(x.grad, other.grad, rtol=5e-5, atol=2e-6)
                for name, parameter in model.named_parameters():
                    oracle = dict(reference.named_parameters())[name]
                    if name.startswith('indexer.'):
                        self.assertIsNone(parameter.grad, name)
                    else:
                        torch.testing.assert_close(parameter.grad, oracle.grad, rtol=5e-5, atol=2e-6, msg=name)

    def test_checkpoint_accumulation_matches_explicit_kl(self):
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            model = factory(config=self.config(), indexer_loss_coeff=0.1, query_chunk_size=3)
            reference = factory(config=self.config(), indexer_loss_coeff=0.1, query_chunk_size=3)
            reference.load_state_dict(model.state_dict())
            for micro in range(2):
                x = torch.randn(2, 13, 16, requires_grad=True)
                inputs = (x, self.positions(x)) if factory is QwenSparseAttention else (x,)
                with aux_loss_scale_context():
                    output = checkpoint(lambda z: model(z, *inputs[1:])[0], x, use_reentrant=False)
                    loss = output.square().mean()
                    bind_aux_loss_scale(loss)
                    (loss / 2).backward()
                prepared = reference.prepare_attention_inputs(*inputs)
                index = prepared[-1]
                if factory is QwenSparseAttention:
                    q, k, v, gate, _ = prepared
                    out, lse = block_sparse_attention(q, k, v, index.indices, block_size=4,
                                                     scale=reference.scaling, query_chunk_size=3)
                    out = reference.project_output(out, gate)
                else:
                    q, k, _ = prepared
                    out, lse = block_sparse_mla(q, k, index.indices, block_size=4,
                                               scale=reference.scaling, query_chunk_size=3)
                    out = reference.project_output(out)
                kl_fn = qsa_indexer_kl_loss if factory is QwenSparseAttention else kpool_indexer_kl_loss
                kl = kl_fn(q, k, lse, index, pool_size=4, scale=reference.scaling, query_chunk_size=3)
                ((out.square().mean() + 0.1 * kl) / 2).backward()
                self.assertTrue(torch.isfinite(model.indexer_loss), f'microbatch {micro}')
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                           rtol=2e-5, atol=2e-7, msg=name)
            self.assertGreater(sum(p.grad.abs().sum() for p in model.indexer.parameters()), 0)
            # With no complete pool the auxiliary graph still supplies finite zero gradients.
            model.zero_grad(set_to_none=True)
            short = torch.randn(2, 3, 16)
            result = model(short, self.positions(short))[0] if factory is QwenSparseAttention else model(short)[0]
            result.sum().backward()
            for name, parameter in model.indexer.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter), msg=name)

    def test_unsupported_contract_and_meta_initialization(self):
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            with self.assertRaisesRegex(ValueError, 'TP=1'):
                factory(config=self.config(), context={'tp_size': 2})
            cp = factory(config=self.config(), context={'cp_size': 2})
            self.assertTrue(type(cp).__name__.startswith('CP'))
            with torch.device('meta'):
                model = factory(config=self.config())
            model.to_empty(device='cpu')
            model.reset_parameters()
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            x = torch.randn(1, 5, 16)
            inputs = (x, self.positions(x)) if factory is QwenSparseAttention else (x,)
            with self.assertRaisesRegex(ValueError, 'custom mask'):
                model(*inputs, attention_mask=torch.ones(1, 5))
            model(*inputs, input_ids=torch.zeros(1, 5, dtype=torch.long), use_cache=False)
            with self.assertRaisesRegex(ValueError, 'KV cache'):
                model(*inputs, use_cache=True)
            with self.assertRaisesRegex(ValueError, 'strictly increasing'):
                model(*inputs, actual_seq_len=(0, 5))


    def test_packed_attention_and_kl_match_document_reference(self):
        """Uneven B2 documents use token-weighted KL and never pool across a boundary."""
        ends = (3, 17, 22, 34)
        ranges = document_ranges(2, 17, ends)
        count = sum(max(0, end-start-3) for _, start, end in ranges)
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            model = factory(config=self.config(), indexer_loss_coeff=0.1, query_chunk_size=3)
            reference = factory(config=self.config(), indexer_loss_coeff=0.1, query_chunk_size=3)
            reference.load_state_dict(model.state_dict())
            for _ in range(2):
                x = torch.randn(2, 17, 16, requires_grad=True)
                other = x.detach().clone().requires_grad_()
                pos = self.positions(x)
                args = (pos,) if factory is QwenSparseAttention else ()
                with aux_loss_scale_context():
                    result = checkpoint(lambda z: model(z, *args, cu_seq_lens=(0, *ends))[0],
                                        x, use_reentrant=False)
                    lm = result.square().mean()
                    bind_aux_loss_scale(lm)
                    (lm/2).backward()
                outputs, losses = [], []
                for b, start, end in ranges:
                    subargs = (tuple(v[b:b+1, start:end] for v in pos),) if args else ()
                    prepared = reference.prepare_attention_inputs(other[b:b+1, start:end], *subargs)
                    q, k, index = prepared[0], prepared[1], prepared[-1]
                    if args:
                        out, lse = block_sparse_attention(q, k, prepared[2], index.indices, block_size=4,
                                                         scale=reference.scaling, query_chunk_size=3)
                        out = reference.project_output(out, prepared[3])
                    else:
                        out, lse = block_sparse_mla(q, k, index.indices, block_size=4,
                                                   scale=reference.scaling, query_chunk_size=3)
                        out = reference.project_output(out)
                    outputs.append(out)
                    kl_fn = qsa_indexer_kl_loss if factory is QwenSparseAttention else kpool_indexer_kl_loss
                    kl = kl_fn(q, k, lse, index, pool_size=4,
                                             scale=reference.scaling, query_chunk_size=3)
                    losses.append(kl * max(0, end-start-3)/count)
                expected = torch.cat(outputs, dim=1).reshape_as(other)
                ((expected.square().mean()+0.1*sum(losses))/2).backward()
                torch.testing.assert_close(result, expected)
                torch.testing.assert_close(x.grad, other.grad)
                flatargs = (tuple(v.flatten(0, 1) for v in pos),) if args else ()
                with torch.no_grad():
                    flattened = model(x.detach().flatten(0, 1), *flatargs, actual_seq_len=ends)[0]
                torch.testing.assert_close(flattened.reshape_as(result), result)
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                           rtol=2e-5, atol=2e-7, msg=name)
            self.assertGreater(sum(p.grad.abs().sum() for p in model.indexer.parameters()), 0)


    def test_packed_padding_matches_unpadded_documents(self):
        """Padding and empty slots affect neither main attention nor the KL denominator."""
        ends, lengths = (3, 17, 22, 34), (2, 9, 0, 12)
        ranges = document_ranges(2, 17, ends, lengths)
        valid = torch.zeros(2, 17, dtype=torch.bool)
        for b, start, end in ranges:
            valid[b, start:end] = True
        count = sum(max(0, end-start-3) for _, start, end in ranges)
        for factory in (QwenSparseAttention, KPoolSparseAttention):
            model = factory(config=self.config(), indexer_loss_coeff=0.1, query_chunk_size=3)
            reference = factory(config=self.config(), indexer_loss_coeff=0.1, query_chunk_size=3)
            reference.load_state_dict(model.state_dict())
            data = torch.randn(2, 17, 16).masked_fill(~valid[..., None], float('nan'))
            x, other = data.clone().requires_grad_(), data.clone().requires_grad_()
            positions = self.positions(x)
            args = (positions,) if factory is QwenSparseAttention else ()
            with aux_loss_scale_context():
                actual = checkpoint(lambda z: model(z, *args, actual_seq_len=ends,
                                                   document_lengths=lengths)[0], x, use_reentrant=False)
                lm = actual.square().sum()
                bind_aux_loss_scale(lm)
                lm.backward()
            expected, losses = torch.zeros_like(other), []
            kl_fn = qsa_indexer_kl_loss if args else kpool_indexer_kl_loss
            for b, start, end in ranges:
                subargs = (tuple(t[b:b+1, start:end] for t in positions),) if args else ()
                inputs = reference.prepare_attention_inputs(other[b:b+1, start:end], *subargs)
                q, k, index = inputs[0], inputs[1], inputs[-1]
                if args:
                    out, lse = block_sparse_attention(q, k, inputs[2], index.indices, block_size=4,
                                                     scale=reference.scaling, query_chunk_size=3)
                    out = reference.project_output(out, inputs[3])
                else:
                    out, lse = block_sparse_mla(q, k, index.indices, block_size=4,
                                               scale=reference.scaling, query_chunk_size=3)
                    out = reference.project_output(out)
                expected[b:b+1, start:end] = out
                loss = kl_fn(q, k, lse, index, pool_size=4, scale=reference.scaling, query_chunk_size=3)
                losses.append(loss * max(0, end-start-3)/count)
            (expected.square().sum()+0.1*sum(losses)).backward()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(actual[~valid], torch.zeros_like(actual[~valid]))
            torch.testing.assert_close(x.grad, other.grad)
            torch.testing.assert_close(x.grad[~valid], torch.zeros_like(x.grad[~valid]))
            torch.testing.assert_close(model.indexer_loss, sum(losses).detach())
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                           rtol=2e-5, atol=2e-7, msg=name)
            # Zero-only microbatches must remain finite and give connected zero gradients.
            model.zero_grad(set_to_none=True)
            empty = torch.full((2, 17, 16), float('nan'), requires_grad=True)
            result = model(empty, *args, actual_seq_len=ends, document_lengths=(0, 0, 0, 0))[0]
            result.sum().backward()
            torch.testing.assert_close(result, torch.zeros_like(result))
            torch.testing.assert_close(empty.grad, torch.zeros_like(empty))
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter), msg=name)
            model.eval()
            with torch.no_grad():
                model(empty, *args, actual_seq_len=ends, document_lengths=(0, 0, 0, 0))
            self.assertIsNone(model.indexer_loss)
            for invalid in ((4, 9, 0, 12), (2, 9), (2, -1, 0, 12), (2, True, 0, 12)):
                with self.assertRaises(ValueError):
                    model(x, *args, actual_seq_len=ends, document_lengths=invalid)

    def test_glm_shared_routes_match_dense_oracle(self):
        """Shared layers keep their own MLA parameters and reuse only discrete token routes."""
        for lengths in (None, (2, 9, 0, 12)):
            config = self.config()
            config.indexer_types = ['full', 'shared', 'shared']
            producer = KPoolSparseAttention(config=config, layer_idx=0, indexer_loss_coeff=0.1)
            shared = KPoolSparseAttention(config=config, layer_idx=1, indexer_loss_coeff=0.1)
            last = KPoolSparseAttention(config=config, layer_idx=2)
            self.assertIsNone(shared.indexer)
            self.assertFalse(any(n.startswith('indexer.') for n, _ in shared.named_parameters()))
            x = torch.randn(2, 17, 16, requires_grad=True)
            ends = (3, 17, 22, 34)
            middle, _, routes = producer(x, actual_seq_len=ends, document_lengths=lengths)
            result, _, forwarded = shared(middle, actual_seq_len=ends, prev_topk_indices=routes,
                                          document_lengths=lengths)
            self.assertIsNone(shared.indexer_loss)
            torch.testing.assert_close(routes, forwarded)
            expected = torch.zeros_like(result)
            for b, start, end in document_ranges(2, 17, ends, lengths):
                local = routes[b:b+1, start:end]
                local = torch.where(local >= 0, local-start, -1)
                q, bank, _ = shared.prepare_attention_inputs(middle[b:b+1, start:end], local)
                tokens = torch.arange(end-start)
                allowed = (local.unsqueeze(-1) == tokens).any(-2)
                scores = torch.einsum('bqhd,bkhd->bhqk', q, bank.expand(-1, -1, config.num_attention_heads, -1))
                probs = (scores*shared.scaling).masked_fill(~allowed[:, None], float('-inf')).softmax(-1)
                out = torch.einsum('bhqk,bkhd->bqhd', probs, bank.expand(-1, -1, config.num_attention_heads, -1))
                expected[b:b+1, start:end] = shared.project_output(out)
            torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-6)
            final, _, no_routes = last(result, actual_seq_len=ends, prev_topk_indices=forwarded,
                                       document_lengths=lengths)
            self.assertIsNone(no_routes)
            final.square().mean().backward()
            for module in (producer, shared, last):
                for name, parameter in module.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            with self.assertRaisesRegex(ValueError, 'requires matching previous'):
                shared(x)
