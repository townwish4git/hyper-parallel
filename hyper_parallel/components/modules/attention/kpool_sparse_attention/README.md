# KPoolSparseAttention

Attention family：GLM 的 NoPE MLA、共享 latent KV 和吸收投影；gate+APE KPool indexer。

```python
from hyper_parallel.components.modules import KPoolSparseAttention

attention = KPoolSparseAttention(config=config, layer_idx=0, indexer_loss_coeff=0.1)
# 替换已加载模块时传 module=source_attention，保留参数对象与 checkpoint 名称。
```

完整模块负责投影、池化选路、原始 token 稀疏 attention、输出投影及可选 indexer KL。
主 attention 和 indexer 保持各自参数；KL 不回传 backbone/teacher。

```yaml
ops:
  pooled_indexer: native
  block_sparse_attention: native
  pooled_indexer_kl: native
```

`native` 为 eager；把三项改为 `cann` 可选择官方融合路径，支持范围外会报错。
无需更换参数或另开模块 backend。`indexer_loss_coeff` 默认0；`query_chunk_size` 默认64，
控制 eager 计算分块，不改变选中 token 预算。

| 文件 | 职责 |
| --- | --- |
| `kpool_sparse_attention.py` | 完整数学、参数构造/复用、主 forward 与辅助损失接线 |
| `kpool_sparse_attention_family.py` | 模块族入口及当前并行支持域 |
| `cp_kpool_sparse_attention.py` | 本地 Q／全局 KV 的 AllGather 执行、跨卡 pool/tail、梯度归属 |
| `indexer.py` | 模型专用的投影、Norm、池化与路由 |
| `indexer_kl_loss.py` | 本 attention 的 teacher 输入约定、KL 计算与有效 query 归一化 |

本目录包含 indexer、主 attention 和 KL 训练目标。两种模型共用的路由、文档边界和块级 teacher
放在 `../pooled_sparse_utils/`；它只是辅助实现，不是第三种 attention。
eager/CANN 内核适配仍在 `components/ops/impl/`，由同一套 `ops` 配置选择。

当前要求 TP=1、零 dropout、无 custom mask、无 KV cache。模块族支持 local 和 KV AllGather CP 成员。
支持 BSH 或展平输入：用 `actual_seq_len` 累计结束位置或含0的 `cu_seq_lens` 指定 packed 文档。
边界使用 host 数据；packed 有效 token 压紧后一次执行投影、整包 TND attention 和 KL。
池化以文档起点对齐，饱和 TopK 的 query 后缀合并为一次 TND indexer 调用，短前缀直接构造路由。
KL 按全部有效 query 数归一化；eager 路径保留独立数学参考。
可用 `document_lengths` 指定每个物理文档槽的有效前缀长度，支持右 padding 和空槽。
padding 输出为0、GLM 路由为-1，不进入池化/teacher/KL；左 padding 和任意 mask 暂不支持。
KPool 要求 NoPE；`config.indexer_types` 选择 full/shared。full 返回原始 token 路由，
shared 经 `prev_topk_indices` 接收，仅复用选路，仍计算自己的 MLA；不重复 indexer/KL。
两层需使用相同 pool size、预算及 packed 边界。
融合内核依赖、KL 目标及独立训练缩放见[接入指南](../../../../../docs/guide/GR与池化稀疏训练.md)。

CP 成员在构建期由 `cp_size > 1` 选择，并由框架绑定 `CPContext`。输入为等长连续序列分片；
`actual_seq_len` / `cu_seq_lens` 和 `document_lengths` 描述全局文档。
只收集主 KV 和 indexer 原始 K（GLM 还含 pooling gates），不收集 hidden states 或重复投影全局 Q。
收集后按每段本地 Q 的末端截取文档 KV 前缀，统一 offset、完整 pool 和逐 query tail；反向复用公共 SUM ReduceScatter。
一张卡没有有效 Q 时仍参与同一通信序列，padding 输出和梯度为零。

**接入范围**：CP2 模块前反向基线已经覆盖 B2、packed/padding、跨卡 pool/tail 和空 Q 分片；
GLM 还覆盖 full→shared 路由传递。indexed-only HF 模型／Trainer 已接入 FSDP＋AG CP，
使用 `PooledSparseCausalLMLoss` 对齐 CE mask、CP 分母与 indexer KL 反向缩放；
允许局部零监督，整条 CP 样本无 LM 监督仍报错。TP、Ulysses／混合与选择性 A2Av 尚未接入。
