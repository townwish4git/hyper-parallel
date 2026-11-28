# Qwen4 Exp QSA 文本训练

`train_sparse_offline.yaml` 从 HF `Qwen4ExpForCausalLM` 构建真实模型，用 `QwenSparseAttention`
替换 indexed attention，并通过现有 TextTrainer 训练 LM 与 indexer。

本入口要求 text config 的所有 `layer_types` 为 `indexed_attention`，`ple_layer_ids` 为空。
保留 HF 的 GR 和 MoE，不把 GDN/PLE 隐式删除或替换成 attention。默认混合模型的 recurrent/PLE 文档 reset
尚未接入，因此此入口针对显式配置的 indexed-only 模型；不宣称覆盖默认完整架构。
GR 在本 recipe 中保留 HF eager；融合 GR 已完成独立的十步训练数值对照，可显式选择。
若使用 `GatedResidual` 替换 hyper-connection 并设置 `ops.gated_residual: cann`，
须满足官方算子的 H/R/C 约束；较小裁剪模型的 R=8 等形状不能因此自动使用融合后端。

## 运行与精度配置

需要安装包含相应模型类的 Transformers，以及提供 `pool_key_indexer`、主稀疏 attention 前反向和
`sparse_lightning_indexer_kl_loss_grad` 的官方 ops-transformer 构建；仅有 CANN 运行时不保证这些符号可用。
修改 YAML 中模型 config 目录、indexed dataset 前缀、tokenizer 的 `vocab_size/eod_token_id/pad_token_id`。
这些值必须与实际模型、预分词数据一致；示例中的数值是占位值。

从仓库根目录运行：

```bash
torchrun --standalone --nproc_per_node=2 --module examples.training_demo.train_text examples/training_demo/qwen4_exp_text/train_sparse_offline.yaml
```

双卡使用 `fsdp_config.dp_shard_size: 2`；单卡改为 `1` 并将进程数改为1。
默认 `cp_size: 1`；TP/EP/PP 保持1。FP32 初始化与主参数、BF16 计算参数、FP32 梯度归约；
`global_batch_size: 4`、`micro_batch_size: 1` 在双卡下对应每卡两次梯度累计。
可通过 `activation_checkpoint.mode: full` 使用现有重计算；Trainer 和优化器不需要专用实现。

## Packed 与算子选择

`TextParallelBatch` 管理位置、label shift 和监督 mask；`PooledSparseRuntime` 每微批转换一次文档边界。
模型 adapter 将边界传给 attention，并跳过 HF 的 dense mask 构造，保留原 HF embedding、decoder、LM head 和 CE。
此 recipe 使用按 EOD 切分的完整 indexed 序列；不把模块级右 padding 支持当成任意数据流水线的 padding 支持。

`ops.pooled_indexer/block_sparse_attention/pooled_indexer_kl` 可选择 `native` 或 `cann`。
`indexer_loss_coeff` 控制 selected-block KL，`query_chunk_size` 控制 eager/teacher 的 query 分块。
packed 有效 token 压紧后使用整包 TND 主 attention、indexer 与 KL，pool 不跨文档。
当前不支持缓存解码、TP/EP/PP、Ulysses／混合及选择性分发。

## FSDP＋CP

四卡可设置 `fsdp_config.dp_shard_size: 2`、`accelerator.cp_size: 2`，启动进程数改为4。
`global_batch_size: 4`、`micro_batch_size: 1` 仍是每个 DP 样本两次累计；CP 切序列，不增加样本数。
attention family 自动选择 local-Q/global-KV AllGather。保持以下 loss 配置：

```yaml
loss_fn:
  _target_: hyper_parallel.models._transformers.pooled_sparse_training.PooledSparseCausalLMLoss
```

该 adapter 将监督 mask 应用于 HF CE，使用 CP 样本的有效 LM token 总数作为分母，
并使 indexer KL 的反向缩放跟随该 CP 样本的权重。Trainer 继续管理 optimizer step 的
全局 token 归一化，FSDP 负责复制参数的梯度同步，不能再手动重复 all-reduce 参数梯度。
允许某个 CP 分片没有 LM 标签；整条 CP 样本完全没有 LM 标签时明确报错。
KL 的有效 query 与 LM 标签是不同集合，不能用 labels mask 删除 prompt 的 indexer 学习。
`output_router_logits` 必须关闭；MoE load-balancing 的跨 CP 统计尚未接入。

验证覆盖 indexed-only 裁剪模型、真实 token、十步相同权重/输入的 FSDP2 与 DP2×CP2 对照、
full checkpoint 与两微批累计。默认混合层模型、预训练权重长期收敛和多模态仍需另行验证。
