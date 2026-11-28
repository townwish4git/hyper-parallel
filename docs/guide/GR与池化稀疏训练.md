# GR 与池化稀疏训练

本页介绍 Qwen gated residual（GR）、QSA 和 GLM KPool 的基础组件。
数学模块与并行执行分开：本次提供可训练的算子、完整 sparse attention 与 KV AllGather CP 成员，不改变公共 Trainer、EP 或优化器。
GR 可替换 HF 子模块；QSA/KPool 提供 packed attention、indexer KL 及 indexed-only 模型的 FSDP＋AG CP 训练配方。

## 能力与实现

| 部件 | PyTorch 参考 | 昇腾融合实现 | 返回值与梯度 |
| --- | --- | --- | --- |
| GR | 分组 offset RMSNorm、低秩 read、inject | `text_gated_residual` 及其官方 autograd 包装 | mixed、可选 injection weights；输入与参数均可导 |
| 池化路由 | 按 query 分块计算评分、选块 | `pool_key_indexer` | 原始 token 索引；离散选路不可导 |
| QSA 主 attention | 按 query 分块的 GQA | `generic_block_sparse_attention` / `generic_block_sparse_attention_grad` | output、detached LSE；Q/K/V 可导 |
| GLM 主 attention | absorbed MLA，共享 KV 的梯度在 FP32 累计 | `sparse_flash_mla` / `sparse_flash_mla_grad` 的 original-token sparse 模式 | output、detached LSE；Q 与共享 KV 可导 |
| 块级 teacher | 从相同路由和 LSE 重建选中 token 的概率，再聚合到块 | 当前为分块 PyTorch 实现 | detached teacher，不反传主模型 |
| indexer KL | 所选完整块上的 KL sum | `sparse_lightning_indexer_kl_loss_grad` | 标量 loss；index Q、pooled K、head weights 可导 |

GR 保持独立单文件 `components/modules/gated_residual.py`，不属于 mHC。
完整 QSA/KPool 模块分别在 `components/modules/attention/qwen_sparse_attention/` 和
`components/modules/attention/kpool_sparse_attention/`；各自的 indexer 留在所属目录。
算子契约及后端集中在 `components/ops/impl/` 下的同名文件，公共入口来自 `components.ops`。
`block_sparse_attention` 族包含独立 Q/K/V 的 `standard` 和共享 KV 的 `mla` 两个变体。

## 配置

`native` 是可求导的 PyTorch eager 实现；`cann` 是官方 ops-transformer 融合实现。
两者使用相同参数、投影、路由及训练目标；未配置时默认 native。没有第二套模块 backend 开关。

```yaml
ops:
  gated_residual: native
  pooled_indexer: native
  block_sparse_attention: native
  pooled_indexer_kl: native
```

融合对照仅将上述四项改为 `cann`：

```yaml
ops:
  gated_residual: cann
  pooled_indexer: cann
  block_sparse_attention: cann
  pooled_indexer_kl: cann
```

上述配置控制下列模块调用的算子。构造或替换完整 attention 使用模块族入口：

```yaml
plan_overrides:
  - match: "model.layers.*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.QwenSparseAttention
        indexer_loss_coeff: 0.1
        query_chunk_size: 64
```

GLM 的目标改为 `hyper_parallel.components.modules.KPoolSparseAttention`。该示例要求
匹配完整 QSA 或 GLM full/shared-indexer attention，混合模型应按实际层路径筛选；它不是完整模型 recipe。
两者均支持 `config=...` 直接构造及 `module=...` 复用源参数，并保留 checkpoint 键。
`query_chunk_size` 控制 eager attention/indexer/KL 的 query 分块，不改变 token 预算。
RoPE、Norm 的算子选择与这四项独立；本次融合对照保持原有 Norm/RoPE 数学。
省略配置时这些族选择 `native`；显式选择 `cann` 后，缺少依赖、符号或不支持的 shape 会报错，
不会在执行失败后静默回退。CANN 运行时、ops-transformer Python 包装、host tiling 和 device binary
必须配套。验证基于未经修改的 ops-transformer master；仅有旧 CANN 中的同名接口不代表能力一致。

## GR 接入

`GatedResidual(config=...)` 可从配置构造；`GatedResidual(module=hf_module)` 复用已加载参数对象，
保留 `hc_norm.weight`、`input_mix_weight_down/up.weight` 和 `block_inject_weight.weight` 的键名。
返回结构为 `mixed` 或 `(mixed, original_residual, injection_weights)`；decoder 负责子层和残差写回。
它不是 mHC Sinkhorn，也不是 attention 的 output gate。

例如 HF `Qwen4ExpForCausalLM` 的替换配置：

```yaml
plan_overrides:
  - match: "model.layers.*.attn_hyper_connection"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GatedResidual
  - match: "model.layers.*.mlp_hyper_connection"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GatedResidual
  - match: "model.hyper_connection_mixer"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.GatedResidual
```

GR 的融合训练支持 FP16/BF16、C=2..10、H 为 256 的倍数且不超过4096、R 为64的倍数且不超过640，
还需满足 workspace 约束。参数 scale 是 `1 + weight`，归一化在每条 H 维 residual stream 内进行。
融合版与 eager 的舍入顺序不同，不保证逐位一致。近零梯度经过 AdamW 归一化后，更新相对误差
可能比梯度误差明显；应结合 FP32 参考、实际 loss 和主参数更新评价，不将短程训练等同长期收敛。

## 池化路由与训练流程

```text
backbone hidden / Q latent（detach）
  → indexer 投影、Norm、池化 → index Q / pooled K / head weights
  → PoolKeyIndexer 评分与离散 TopK → 完整块 IDs + 当前 query 的可见尾块
                                         │
主 attention 的 Q/K/V 或 Q/shared KV ──────┤
  → 稀疏 attention → output + detached LSE ┘
  → 从相同的主 Q/K、路由、scale、LSE 聚合块级 teacher（detach）
  → pooled_indexer_kl → indexer 投影/Norm/池化参数梯度
```

`KPoolIndexer` 使用 token K 的 LayerNorm、gate+APE 的逐通道池化和 learned head weights；
当前要求 NoPE 与 always-select-tail。`QSAIndexer` 使用块平均、offset RMSNorm，以及块首位置的
partial RoPE。二者可从 config 构造或复用对应 HF indexer 的参数。

独立 indexer 的 `forward` 返回不可导的原始 token 索引。完整 attention 则调用一次 `project/pool`，
只在选路时关闭梯度，把同一份带图的 indexer 表示交给 KL；无需调用方重复投影或手工拼接。
官方 PoolKeyIndexer 自带 `1/sqrt(D)` 评分缩放。其 tail 表示文档最终残余块，因此适配层另外生成
**每个 query 当前未满块的可见 token**。未超过预算的前缀选择全部可见完整块，无需评分。
池化 key 只用于 indexer 打分，不能替换主 attention 的原始 token KV。

主 attention 输入为 `[B,S,H,D]`，完整块 IDs 为 `[B,S,K]`，无效槽为 -1。
`block_sparse_attention(q,k,v,...)` 用于 QSA；`block_sparse_mla(q,kv,...)` 用于 GLM，
其中 `kv` 是 `[B,S,1,512]`。GLM 将 K 上投影吸收到 Q、V 上投影放到 attention 后，
不展开各头 K/V；softmax scale 仍按原 QK 维度定义，而非改成 `1/sqrt(512)`。
无 sink 通过官方 kernel 必需的 `-inf` sink 表达，其概率质量为零。

```python
from hyper_parallel.components.ops import block_sparse_mla, pooled_indexer_kl
from hyper_parallel.components.modules.attention.pooled_sparse_utils.indexer_kl_loss import sparse_block_teacher

# q_absorbed / kv_latent 是主 attention 输入；block_ids 来自同一次 indexer 选路。
out, lse = block_sparse_mla(q_absorbed, kv_latent, block_ids, block_size=16, scale=256**-0.5)
teacher = sparse_block_teacher(q_absorbed, kv_latent, lse, block_ids, pool_size=16, scale=256**-0.5)
kl_sum = pooled_indexer_kl(index_q, pooled_k, head_weights, block_ids, teacher, pool_size=16)
loss = lm_loss + kl_coefficient * kl_sum / valid_query_count
```

两种 attention 均在各自目录的 `indexer_kl_loss.py` 定义训练目标：QSA 使用完成 Norm/RoPE 的
主 Q/K，KPool 使用 absorbed Q 和共享 latent KV。它们复用 `pooled_sparse_utils` 的块级 teacher
及底层 KL 算子，但模型侧决定输入语义、有效 query 归一化和损失接线；GLM shared 层不再计算 KL。

低层 `pooled_indexer_kl` 返回 sum。完整模块按全部文档的有效 query 总数
`sum(max(document_length-pool_size+1, 0))` 归一化；无 packed/padding 时等于 `B * max(S-pool_size+1, 0)`。
不是把各篇文档的 mean KL 等权平均；没有完整块时返回与 indexer 参数相连的零损失。
`indexer_loss_coeff` 默认0，显式正值才启用该辅助目标。系数应用后通过公共
`aux_loss_auto_scale` 接入 backward；`module.indexer_loss` 仅保存 detached、未乘系数的均值用于观测。

Trainer 已有辅助 loss 缩放上下文，无需修改。本轮重计算验证使用 `use_reentrant=False`；
没有把它扩大为所有 checkpoint 模式均已验收。独立训练循环应采用同一契约：

```python
from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale

with aux_loss_scale_context():
    output = attention(hidden_states, position_embeddings)[0]  # QSA；GLM 不需要 position_embeddings
    lm_loss = compute_lm_loss(output)
    bind_aux_loss_scale(lm_loss)
    (lm_loss / accumulation_steps).backward()
```

模块注入的 KL 跟随 LM 的 backward multiplier；不再把 detached `indexer_loss` 加入可导 loss，
也不要在模块已注入时再次计算并添加 KL。LM 标量的数值仍是 LM；观测 total loss 可另加 detached KL。
多卡归一化留给未来并行实现，不能直接推广上述单设备分母。
无完整块的 query 对该目标贡献为零；强制尾块参与主 attention，但不加入本目标的候选归一化。
teacher 是**所选完整块上的归一化分布**，不是全量 dense teacher，不能替代独立定义的 dense warmup。
这是一种显式的稀疏训练目标，不声称已经复现 GLM/Qwen 的完整预训练配方。

## Packed 与 GLM 跨层共享

完整 attention 接受 `[B,S,H]`，或展平的 `[T,H]`。沿用两种边界格式：

- `actual_seq_len=(3, 20, 2115)`：不含起始0的累计文档结束位置。
- `cu_seq_lens=(0, 3, 20, 2115)`：含起始0；两者同时给出时必须一致。

边界覆盖全部 token；B>1 时每篇文档不能跨 batch 行。元数据使用 host tuple/list 或 CPU 整数向量，
在模型前准备一次，避免每层等待设备 `.tolist()`。右 padding 通过 host `document_lengths` 表达；任意 attention mask 仍不支持。
QSA 的 cos/sin 由调用方按文档内 position IDs 生成；累计长度不自动替代 RoPE 的位置输入。

首版按文档执行投影、池化、主 attention、teacher 和 KL，之后拼回原顺序。每篇重新起算 block/tail，
不构造全局 `S×S` 文档 mask；eager 的分块参考仍会临时构造 query chunk 的局部 mask。
融合后端沿用已有单文档 kernel，不声明一个调用处理整包变长文档；多短文档会增加 launch 次数。
LM 的跨文档标签隔离仍由数据/loss 层负责，例如忽略文档末 token 的 next-token 预测。

GLM 沿用 `config.indexer_types` 和 HF 的 `prev_topk_indices`：

```python
# config.indexer_types = ["full", "shared"]
first = KPoolSparseAttention(config=config, layer_idx=0, indexer_loss_coeff=0.1)
second = KPoolSparseAttention(config=config, layer_idx=1)
y, _, routes = first(x, actual_seq_len=ends)
z, _, _ = second(y, prev_topk_indices=routes, actual_seq_len=ends)
```

full 层拥有 indexer 并训练 KL；shared 层没有 indexer，保留本层自己的 MLA 投影，只复用离散 token 路由。
仅当下一层为 shared 才返回路由；连续 shared 层可继续传递。路由不保存在模块跨 forward 缓存中，
避免 checkpoint 重放或新 microbatch 读到旧状态。

路由为 INT32 的原始 token 索引，包含 forced tail；BSH 输入返回 `[B,S,budget+pool-1]`，
展平输入返回 `[T,budget+pool-1]`，无效槽为-1。packed 下索引相对于各 batch 行起点，
接收层按相同文档边界还原局部 block。生产/消费层必须保持 pool size、预算和 packed 边界一致；
不能把另一批样本的路由拿来复用。`shared` 层不重复计算或注入 indexer KL。

## 融合限制与验证范围

- PoolKeyIndexer：D128，FP16/BF16，4/8/16/32/64 个 index heads，pool=1..128。
  token 预算需能被 pool 整除；不超过2048，或为3072/4096/5120/6144/7168/8192。
  原生与融合 TopK 对并列分数可能选择不同块，比较应使用集合并区分固定路由与独立路由。
- QSA 主 attention：D≤256、Q heads 能被 KV heads 整除，GQA group≤256；pool≤128，
  group>128 时 pool≤64。QSAG 前后向使用不同的 pattern 布局，适配层统一其语义。
- GLM 主 attention：共享一个 D512 KV head，Q heads≤128，FP16/BF16；只使用官方 original-token 模式。
  Q、KV 在 kernel 入口连续化；token IDs 的展开不是 KV 张量展开。
- KL：保持实际1..8192块容量，不能填到512等档位来改变推断的预算。QSA 的4个 index heads
  在 KL 入口补零到8个，保持打分不变。FP16 使用 loss scaling，并同时检查很小的梯度。
- 完整 QSA/KPool 模块支持单设备 BSH/展平输入、B≥1、含文档右 padding 的 packed 因果训练、零 dropout；
  `attention_mask` 与 KV cache 必须为 None。未知 forward 参数明确报错。KPool 要求 NoPE，支持 full/shared 路由。
  family 构造阶段拒绝 TP>1；CP>1 选择 local-Q/global-KV AllGather 成员。QSA 返回 `(output, None)`，
  KPool 保留 `(output, None, routes)`，供 shared 层复用 token 路由。
- indexer 模块支持无 padding 的 BSH 和累计长度表示的 packed 文档，文档不能跨 batch 行。
  主 attention/indexer/KL 使用独立 Q/K 累计边界的整包 TND；pool 和 teacher 仍隔离文档。
  完整默认混合模型的 packed、左 padding、TP/EP、编译、高阶导数和长程收敛尚不在本次验收范围。
- native 参考按 query 分块限制临时矩阵；训练 autograd 仍可能保存多个分块，不是长序列节省显存方案。

共享用例覆盖 native 公式、输出/梯度、teacher 隔离与真实后端。真实模型证据按场景记录在 PR：
GR 为裁剪 HF 两层训练；QSA 为原 attention 宽度的单层饱和预算训练；GLM 为保留原 attention
头维度但裁剪 hidden/down 宽度的共享 D512 单层训练，均不能推断为完整模型已验收。

64头共享 KV 的融合梯度使用局部绝对容差：BF16 为0.025（原0.02），FP16为0.004（原0.003）；
relative L2、rtol、输出、其他梯度与 native/oracle 检查均不放宽。
这是针对多头累加后少数抵消坐标的舍入误差；原始超限数、FP32定位及训练对照在 PR 中保留。

参考：[官方 GR](https://atomgit.com/cann/ops-transformer/tree/master/mhc/text_gated_residual)、
[PoolKeyIndexer](https://atomgit.com/cann/ops-transformer/tree/master/attention/pool_key_indexer)、
[SparseFlashMla](https://atomgit.com/cann/ops-transformer/tree/master/attention/sparse_flash_mla)、
[MindSpeed-MM QSA](https://github.com/Ascend/MindSpeed-MM/tree/master/mindspeed_mm/fsdp/ops/qsa)。

## Packed 与右 padding 的输入契约

`actual_seq_len` 是不含0的累计物理文档结束位置；`cu_seq_lens` 含起始0，两者同时提供时必须一致。
物理槽必须覆盖整个 B*S，文档不能跨 batch 行。可选 `document_lengths` 是每个槽的有效前缀长度，
不是累计位置；未传时整个槽有效。不指定 packed 边界时，每个 batch 行就是一个槽。

```python
# B=2、S=17：四个槽分别长3、14、5、12；有效文档长2、9、0、12。
output = attention(
    hidden_states,
    # QSA 还需传入按文档内位置生成的 position_embeddings。
    actual_seq_len=(3, 17, 22, 34),
    document_lengths=(2, 9, 0, 12),
)[0]
```

长度在数据输入边界准备为 host tuple/list 或 CPU 整数向量，避免每层读取 NPU mask。
本实现压紧所有文档的有效 token，用整包 TND 主 attention 与 KL，再将输出放回物理位置，不物化 S² mask。
padding 输出为0、GLM 导出的 padding 路由为-1；全 padding 的 microbatch 返回有梯度连接的零输出。
pool 仍严格按文档分界；饱和选路的各文档 query 后缀合并为一次 TND indexer 调用，短前缀直接生成路由。

QSA 的 cos/sin 由调用方用文档内位置构造；累计长度负责可见性，不能替代 RoPE 位置。
GLM 是 NoPE。GLM full/shared 层必须使用相同物理边界和有效长度，不能复用其他 batch 的路由。

LM loss 仍由数据与 loss 层管理。若 labels 已是 next-token 目标，应屏蔽每篇文档最后一个有效
query 及所有 padding；若使用 HF 内部 shift 的原始 labels，则应屏蔽文档首 token 和 padding。
不能把 attention 输出置零当作已经屏蔽了 CE。当前 CP recipe 允许局部分片无 LM 监督，
但整条 CP 样本无 LM 监督会明确报错；尚未定义纯辅助目标样本的训练权重与跳步策略。

KL 按有效文档的 `max(length-pool_size+1,0)` 加权，不把 padding 算入分母。仅在完整 forward
完成时更新观测值，避免 checkpoint early-stop 将日志覆盖成某一篇文档的局部 KL。

实际 HF TextModel 的 attention replacement 还需在模型入口避免先构造 dense mask，并传递上述
host 元数据。当前验证的两层模型全部为 indexed attention；默认模型混合的 KDA/GDN/PLE 等
序列算子还需各自处理文档 reset，不能由 sparse attention 的 packed 支持推断整模型已经支持。
indexed-only 的正式 HF 模型/Trainer 支持 FSDP＋AG CP；默认混合模型、左 padding、任意 mask 与 TP 尚未接入。

## HF 模型、Trainer 与 FSDP＋CP

- [Qwen4 Exp QSA recipe](../../examples/training_demo/qwen4_exp_text/README.md)：真实 HF CausalLM，保留 GR/MoE/embedding/LM head。
- [GLM5 Next KPool recipe](../../examples/training_demo/glm5_next/README.md)：真实 HF conditional generation 模型的文本分支，保留 mHC 和 full/shared 路由。

这两个入口要求显式的 indexed-only config；默认 GDN/KDA/PLE 混合结构的 packed reset 不在当前范围。
模型 adapter 在 text model 边界传入文档元数据并跳过 dense mask，数据适配器负责一次性 host 边界转换。
label shift、监督 mask、LM 归一化、aux 缩放与 optimizer 沿用现有数据/Trainer 契约。
单卡与 FSDP 使用同一 recipe，通过进程数和 `dp_shard_size` 切换；四卡可设 DP2×CP2，TP/EP/PP 保持1。
GR 融合在两层裁剪 HF 模型的十步对照中，loss 最大/平均差约4.43e-4/2.20e-4，
裁剪前全模型梯度范数最大相对差约0.132%。近零梯度受 AdamW 放大时仍可能出现较大的更新相对差；
保留原始误差记录，但不再将逐元素严格门限作为当前形状范围内继续接入的阻塞条件。
这不代表预训练完整模型长期收敛已验收，也不改变公共精度检查阈值。

### 模块级 KV AllGather CP

QSA 收集原始主 K/V 与 indexer K；GLM 收集主 latent KV、indexer K 和 pooling gates。
输入保持等长连续 token 分片，Q 只在本地投影；CP 反向复用公共 SUM ReduceScatter。
全局文档长度决定每个本地 Q 的原文档 offset，pool 起点始终对齐文档，跨卡 tail 也参与因果 attention。
收集后截取各本地 query 区间末端对应的 KV 前缀，使 TND 右对齐因果与真实 offset 一致。

模块族已有 local/CP 自动选型，相关执行位于各 attention 目录的 `cp_*.py`，公共坐标辅助位于
`pooled_sparse_utils/cp_layout.py`。完整模型 recipe 使用 `PooledSparseCausalLMLoss` 接入 AG CP；
loss adapter 聚合 CP 样本的监督数量与 CE，并将对应的反向缩放传给 indexer KL；
复制参数复用现有 FSDP 归约，不增加第二次手动归约。
选择性块分发、A2Av、TP 或 Ulysses/混合不在当前 AG 基线中。

Ascend 910B 上，官方 QSAG 反向不支持确定性执行；QSA recipe 保留非确定性配置。
GLM 的确定性对照应在进程初始化前设置 HCCL 确定性选项，并启用 Torch 确定性算法。

### 当前融合算子的初始化限制

`SparseFlashMlaMetadata` 在部分 CANN／torch_npu 组合中存在初始化顺序问题：先执行该
metadata 算子、再首次建立 HCCL 通信、然后重新执行 metadata，可能触发 AICPU `507018`。
GLM 原始 token 稀疏模式和 CSA2 的滑窗 metadata 参数均可复现；这不是 GLM 独有的数学问题。
CSA2 的缓存命中可能避开再次调用，但改变形状或文档边界后不能依靠缓存保证安全。

在任何 metadata 调用前先完成一次 HCCL collective 的诊断对照通过，正常 Trainer 的
FSDP 参数通信先于 attention 执行时也已完成十步训练对照。底层初始化交互仍待修复；
本实现不修改官方内核，也不在每层 attention 中插入额外通信。混合参考／分布式执行
的自定义验证程序应检查这一初始化顺序，不能把 metadata 故障误判为梯度不一致。
