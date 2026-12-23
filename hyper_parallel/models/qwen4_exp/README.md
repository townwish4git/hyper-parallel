# Qwen4 Exp 训练指南

本目录提供基于 HyperParallel 公共模块族和本地 Qwen4 Exp 实现的训练入口，支持单卡和单机 8 卡训练。
训练使用 [VLM Trainer 入口](../../../scripts/train_vl.py)。下面以本地 Qwen4 Exp 配置/权重和
messages JSONL 数据为例（纯文本可用 WikiText-103，真实图文可用多模态 messages），训练命令默认跑 100 步。

## 1. 目录结构

```text
hyper_parallel/models/qwen4_exp/
├── README.md                          # 训练指南
├── __init__.py                        # 仅暴露 get_adapter_spec() 注册入口
├── modeling_qwen4_exp.py              # 视觉塔、文本解码器、输出头和可选 MTP
├── qwen4_exp_spec.py                  # 模型注册、布局、物化和原生并行绑定
├── checkpoint_mapping.py              # GDN 权重转换与 checkpoint mixin
├── sequence.py                        # CP 上下文、连续切片与诊断输出恢复
├── components/
│   ├── gated_delta_net.py             # GDN 模型族构造与 local/CP 变体
│   └── moe.py                         # 路由专家与公共 GroupedExperts/EP 对接
├── data/
│   └── batch.py                       # Qwen4 Exp 批处理与 CP 输入约定
├── recipe/
│   ├── qwen4_exp.yaml                 # 全量训练配方（八卡 FSDP8 + CP2 + EP2）
│   ├── qwen4_exp_cropped.yaml         # 裁剪训练配方（保留全量词表/processor 资产）
│   └── run.sh                         # 单卡/八卡启动脚本
```

模型直接由公共模块族构造，不依赖 Codegen
生成物；本目录不提交 `generated/`。如需查看导出源码或差异，可按
[Codegen 指南](../../../docs/guide/codegen.zh.md) 运行，并将输出放到
`./outputs/qwen4_exp/codegen`。

## 2. 原始模型与高性能实现

[官方 Qwen4 Exp 源码](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)
由 Transformers 5.24.1 提供，包含视觉塔、文本解码器、GDN、QSA、MoE、PLE 和 MTP 定义。
[本地实现](modeling_qwen4_exp.py)由 `Qwen4ExpForConditionalGeneration` 组装网络，
`Qwen4ExpTextModel` 和 `Qwen4ExpTextDecoderLayer` 按 `layer_types` 选择 GDN 或 QSA；
Trainer 根据 `accelerator` / `fsdp_config` 建立拓扑并切分参数。

| 模块     | 模型族/实现                                                                                                                                                                                                     | 作用                                 |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| 混合注意力  | 公共 [GatedDeltaNetModule](../../components/modules/attention/gated_delta_net/)、[CPGatedDeltaNetModule](../../components/modules/attention/gated_delta_net/cp_gated_delta_net.py)、HF `Qwen4ExpTextAttention` | GDN 使用短卷积和递推状态；QSA 使用索引/块稀疏注意力     |
| 前馈网络   | 公共 `GroupedExpertsModule` / `EPGroupedExperts`、HF `Qwen4ExpTextMLP`                                                                                                                                        | 路由专家使用分组矩阵乘和 EP 分发；共享专家与路由复用 HF 实现 |
| 归一化与残差 | HF RMSNorm、`Qwen4ExpTextGatedResidual`                                                                                                                                                                     | 保留 hyper-connection 残差流和 HF 混合顺序   |
| PLE    | HF `Qwen4ExpTextPLELayer` + 本地 `_SequenceHistory`                                                                                                                                                          | 保留哈希、卷积、EOS 屏蔽和 padding mask 语义    |
| 视觉输入   | HF vision block / merger / RoPE + 本地 `Qwen4ExpVisionPatchProjection`                                                                                                                                       | 视觉 patch 使用等价线性整块投影，保留五维卷积参数       |
| 位置编码   | HF `Qwen4ExpTextRotaryEmbedding` / `Qwen4ExpVisionRotaryEmbedding`                                                                                                                                         | 非持久 RoPE buffer 在 meta 物化后重建       |
| MTP    | [modeling_qwen4_exp.py](modeling_qwen4_exp.py)                                                                                                                                                              | 单层草稿预测，共享词嵌入和输出头                   |
| 权重转换   | [checkpoint_mapping.py](checkpoint_mapping.py)                                                                                                                                                              | GDN QKV/卷积行排列、专家/PLE 分片和 HF 格式往返   |

### 配置与权重契约

主要裁剪值：

| 配置项                    |                            裁剪值 |
| ---------------------- | -----------------------------: |
| 文本解码器层数 / 隐藏维度         |                        8 / 256 |
| 层类型                    | 6 层 GDN + 2 层 QSA（每 4 层一个 QSA） |
| GDN K/V 头数 / 头宽        |                   4 / 12，头宽 32 |
| QSA 查询/KV 头数 / 头宽      |         8 / 2，头宽 64；压缩比 4，预算 8 |
| MoE 路由专家 / 每 token 选择数 |                        32 / 10 |
| PLE 层号 / 嵌入维度          |                      2、6 / 256 |
| 视觉塔层数 / 隐藏维度           |                        2 / 128 |
| 词表大小                   |                           4096 |
| MTP                    |                      1 层，共享词嵌入 |

- 对照实现为 Transformers 5.24.1 的 `transformers.models.qwen4_exp`；该版本超出仓库默认的
  Transformers 版本范围，建议使用独立环境。模型接口和权重往返也在仓库支持的 Transformers 5.19.0
  上验证过。仅在实际加载模型时导入对应的 Transformers 模块。
- 训练使用完整序列，关闭 KV cache；传入非空缓存或显式开启 `use_cache` 会报错。
- 多模态注册键为 `qwen4_exp`，保留已有 `qwen4_exp_text` 的纯文本配方和注册；两种架构前缀相同，
  注册查找与导入顺序无关。
- HF 检查点按 Q、K、V 分段，训练参数按 K 头分组；`from_pretrained`、HyperParallel 加载器及
  `save_pretrained` 使用模型实例声明的双向转换，直接调用 Torch `state_dict()` 得到的是训练布局，
  手工导入 HF 字典时须先调用 `convert_gdn_state`。
- GDN 构造顺序会影响相同随机种子下的初始权重，跨版本比较应加载同一份权重。

### 视觉与并行实现

- 视觉塔在创建 PatchEmbed 时直接创建整块投影，仍由 HF 执行 patch 重排、视觉块和合并层；
  完整 patch 使用等价线性投影并保留原来的五维卷积权重。
- 训练配方固定 TP=1、PP=1；`qwen4_exp_spec.py` 会对 TP/PP 大于 1 直接报错。
- 默认单机 8 卡拓扑为 FSDP8 + CP2 + EP2：普通参数按 8 卡分片，专家数据并行分片度为 4，
  CP 与 EP 叠加；视觉塔、共享专家和路由在 CP 组内复制。
- GDN 使用 CP2 Ulysses，K、V 头数均须能被 CP 度数整除；QSA 和 PLE 通过可微 AllGather
  恢复完整上下文，再沿原查询区间切回。输入长度须为 CP 度数的整数倍。
- 训练使用完整未拼接序列，不支持拼接独立文档；MTP 仅支持 1 个草稿层且共享词嵌入和输出头。

## 3. 准备环境和数据

### 环境

从仓库根目录运行下列命令。先用 `npu-smi info` 确认可用设备，激活 CANN 和安装了 HyperParallel
的 Python 环境。请根据本机设备和 CANN 版本安装匹配的 PyTorch、torch\_npu、torchvision 以及
仓库要求的 Transformers；使用 `python -m pip install --no-deps -e .` 指向本工作树，避免默认
依赖约束把本地验证所需的 Transformers 版本降级。

- [用 uv 安装开发环境](../../../docs/installation.zh.md#5-用-uv-管理开发依赖)
- [用 Docker 构建和启动容器](../../../docker/OVERVIEW.zh.md#快速开始)

### 模型来源

当前模型目录通过本地 `config_path` 读取配置并随机初始化权重，适合从头训练；已有 HF 格式权重可
通过 `model.pretrained_model_name_or_path`（或 `load_model`）加载，模型类也支持按 HF 格式保存和
重载。`MODEL_DIR` 需包含 `config.json`、processor、分词器和聊天模板：

```text
$MODEL_DIR/
├── config.json
├── processor_config.json / preprocessor_config.json
├── tokenizer.json / tokenizer_config.json
└── chat_template.json 或 chat_template.jinja
```

训练配置和验证脚本默认使用本地文件，不会自动下载模型；如使用官方配置，请先将所需文件放到本地
目录。精度验证的参考实现为 Transformers 5.24.1；当前分支 Trainer 路径在 Ascend 910B3 上使用
Transformers 5.19.0 环境验证（见第 5 节）。

### 训练数据

训练数据示例使用 WikiText-103（`Salesforce/wikitext` 的 `wikitext-103-raw-v1` 训练集）。
将每条 `text` 记录整理为 JSONL，每行使用标准 `messages` 数组，assistant 消息为待训练文本，
最后一条消息必须为 assistant。示例：

```jsonl
{"messages":[{"role":"user","content":"Continue the following text."},{"role":"assistant","content":"WikiText-103 training text."}]}
```

真实图文数据使用同样的 `messages` 格式，`content` 使用多模态列表；图片路径相对于 JSONL 所在目录：

```jsonl
{"messages":[{"role":"user","content":[{"type":"image","image":"images/0000_0.png"},{"type":"text","text":"Describe the image."}]},{"role":"assistant","content":[{"type":"text","text":"..."}]}]}
```

本次 Trainer 验证使用的 `llava_1k_en` 即为此格式的 1000 条真实图文对话数据，属于本地开发验证
数据，不随仓库提交。WikiText-103 只是公开、可复现的纯文本示例，训练配方只依赖
`QWEN4_EXP_DATA` 指向的 JSONL 路径，不要求必须使用 WikiText-103。

`QWEN4_EXP_DATA`（兼容 `DATA`）指向该 JSONL 文件。数据按以下顺序进入模型：

1. `AutoProcessorTransform` 调用本地 processor，生成输入和对话监督标签；最后一条消息必须来自
   assistant，padding 位置的标签填 `-100`，不参与 loss。
2. `Qwen4ExpParallelBatch` 负责批处理和 CP 输入约定；每个样本必须有可监督回复，编码后不能超过
   `dataset.data_config.max_seq_len`（默认 2048）。
3. 模型内部准备全局 position、mask、PLE 输入后再沿 CP 切分；当前不支持把多个独立文档拼进同一条
   序列，序列长度必须是 CP 度数的整数倍。

只训练主模型时在启动命令中追加 `--model.mtp_loss_weight=0.0`。

## 4. 快速开始

### 启动选项

| [启动选项](recipe/run.sh) | 模型配置                                 | 设备数 | 全局批量 | 序列长度上限 |
| --------------------- | ------------------------------------ | --: | ---: | -----: |
| `--single`            | [全量训练配置](recipe/qwen4_exp.yaml)（覆盖并行度） |   1 |    4 |   2048 |
| `--distributed`       | [全量训练配置](recipe/qwen4_exp.yaml)        |   8 |    4 |   2048 |
| `--single --cropped`  | [裁剪训练配置](recipe/qwen4_exp_cropped.yaml)（覆盖并行度） |   1 |    4 |   2048 |
| `--distributed --cropped` | [裁剪训练配置](recipe/qwen4_exp_cropped.yaml) |   8 |    4 |   2048 |

`recipe/` 下保留两份训练启动配方，`model._target_` 统一使用
`hyper_parallel.models.qwen4_exp.modeling_qwen4_exp.load_model`：

- [qwen4_exp.yaml](recipe/qwen4_exp.yaml)：全量启动，使用 `model.config_path` 指向的本地完整配置；
  设置 `model.pretrained_model_name_or_path` 可加载已有 HF checkpoint；
- [qwen4_exp_cropped.yaml](recipe/qwen4_exp_cropped.yaml)：裁剪启动，在 `model.config` 中覆盖
  解码器/注意力/MoE/PLE/视觉维度，保留 `config_path` 中的词表、token id 和 processor 资产。

配方默认 `micro_batch_size=1`、`global_batch_size=4`、`max_steps=100`，未设置
`pretrained_model_name_or_path` 时按配置随机初始化权重。`model.mtp_loss_weight=0.1`，
设为 `0.0` 可关闭 MTP。默认单机 8 卡拓扑为 FSDP8 + CP2 + EP2。启动脚本读取
`QWEN4_EXP_MODEL_DIR`（兼容 `MODEL_DIR`）、`QWEN4_EXP_WEIGHTS`、`QWEN4_EXP_DATA`（兼容 `DATA`）
和 `QWEN4_EXP_RECIPE`，也支持在命令行末尾用 `--field=value` 覆盖配置。需要原生 Transformers
基线时可调用 `load_model(..., force_hf=True)`。

所有命令从仓库根目录运行。脚本和配方默认从本地 HF 配置随机初始化权重；设置
`QWEN4_EXP_WEIGHTS` 可从本地 HF checkpoint 加载权重。

### 单卡

```bash
export QWEN4_EXP_MODEL_DIR=/path/to/qwen4_exp
export QWEN4_EXP_DATA=/path/to/wikitext103_messages.jsonl

bash hyper_parallel/models/qwen4_exp/recipe/run.sh --single
```

快速检查一步训练可追加 `--training.max_steps=1`。`--single` 启动 1 个训练进程，并把 CP、EP、
FSDP 分片度覆盖为 1；`NPROC_PER_NODE` 可覆盖进程数。使用裁剪配方可追加 `--cropped`：

```bash
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --single --cropped \
  --training.max_steps=1
```

从本地 HF checkpoint 加载权重：

```bash
export QWEN4_EXP_WEIGHTS=/path/to/qwen4_exp_hf_checkpoint
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --single
```

原生 Transformers 基线可通过模型入口 `load_model(..., force_hf=True)` 构造：

```python
from hyper_parallel.models.qwen4_exp.modeling_qwen4_exp import load_model

model = load_model("/path/to/qwen4_exp_hf_checkpoint", force_hf=True)
```

`force_hf=True` 用于原生 Transformers 单卡基线：该路径不会应用 HyperParallel 模型族的分片与并行协议，
不会进入模型族 ShardingPlanner，也不要求模块实现 HP 并行协议；多卡并行训练请使用默认高性能实现。
该行为已由 Ascend 910B3 单卡 500 步 Trainer 验证覆盖。

### 直接使用 YAML

不使用 `run.sh` 时，可以把配方直接交给 `scripts/train_vl.py`；八卡示例为：

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 --module scripts.train_vl \
  hyper_parallel/models/qwen4_exp/recipe/qwen4_exp.yaml \
  --model.config_path="$QWEN4_EXP_MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$QWEN4_EXP_MODEL_DIR" \
  --dataset.data_path="$QWEN4_EXP_DATA"
```

裁剪配方可直接替换为 `hyper_parallel/models/qwen4_exp/recipe/qwen4_exp_cropped.yaml`。
调整 CP/EP/FSDP 时同步覆盖 `--accelerator.cp_size`、`--accelerator.ep_size`、
`--fsdp_config.dp_shard_size`、`--fsdp_config.edp_shard_size`。追加
`--model.pretrained_model_name_or_path="$QWEN4_EXP_MODEL_DIR"` 可从本地 HF checkpoint 加载权重。

### 单机 8 卡

```bash
export QWEN4_EXP_MODEL_DIR=/path/to/qwen4_exp
export QWEN4_EXP_DATA=/path/to/wikitext103_messages.jsonl

bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed
```

`--distributed` 默认启动 8 个训练进程，使用配方的 FSDP8 + CP2 + EP2（TP=1、PP=1）。
配方默认 `micro_batch_size=1`、`global_batch_size=4`；八卡拓扑中 `dp_size=4`，CP 组内共享
数据副本，每个数据副本每步执行 1 个 micro-batch；单卡模式按 Trainer 规则累积 4 个 micro-batch
到全局 batch 4。学习率固定为 `1e-5`，优化器开启 FP32 主参数并配合
`fsdp_config.mix_precision.reduce_dtype: float32`。

### 保存和恢复检查点

配方默认关闭检查点保存。以下示例使用相同的八卡配置在第 5 步保存 Trainer 分布式检查点，再从该
检查点恢复到第 10 步；`training.max_steps` 表示目标总步数：

```bash
bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed \
  --checkpoint.save_ckpt=true --training.max_steps=5

bash hyper_parallel/models/qwen4_exp/recipe/run.sh --distributed \
  --checkpoint.restore_from=./outputs/qwen4_exp/global_step_5 \
  --checkpoint.save_ckpt=true --training.max_steps=10
```

单卡使用 `--single`。当前精度验证尚未覆盖多卡断点续训，正式使用前请先用小模型确认保存和恢复路径。

### Codegen

本目录不包含 `generated/` 生成物，模型训练不依赖 Codegen。若需要查看导出源码或差异，可按
[Codegen 指南](../../../docs/guide/codegen.zh.md) 运行：

```bash
python -m hyper_parallel.codegen generate \
  --config hyper_parallel/models/qwen4_exp/recipe/qwen4_exp.yaml \
  --output ./outputs/qwen4_exp/codegen
```

输出仅用于查看，不要提交到仓库。

## 5. 验证

使用裁剪配方、真实图文数据（本地开发验证数据 `llava_1k_en`，1000 条）
和共享裁剪初始权重，通过 Trainer 完成 500 步对照（Transformers 5.19.0 + torch_npu 环境）。`global_batch_size=4`、
`micro_batch_size=1`、`mtp_loss_weight=0.0`；分别统计 loss 和裁剪前全局梯度范数的平均绝对误差
（MAE）与平均相对误差（MRE）：

| 对照 | 步数 | loss MAE | loss MRE | grad MAE | grad MRE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transformers 单卡 → HP 单卡 | 150（提前停止） | 0.001533 | 0.0130% | 0.008777 | 0.5403% |
| Transformers 单卡 → FSDP4 四卡 | 500 | 0.000827 | 0.0071% | 0.002785 | 0.1887% |
| Transformers 单卡 → FSDP4+CP2+EP2 四卡 | 500 | 0.000791 | 0.0068% | 0.003326 | 0.2268% |
| Transformers 单卡 → FSDP8+CP2+EP2 八卡 | 500 | 0.000806 | 0.0070% | 0.003121 | 0.2114% |
| FSDP4 四卡 → FSDP4+CP2+EP2 四卡 | 500 | 0.000684 | 0.0059% | 0.002850 | 0.1977% |

结论：

- 所有对照的 loss 和 grad_norm 均满足 MAE ≤ 0.01 或 MRE ≤ 1% 的误差标准。
- loss 同时满足最大绝对误差 < 0.01、最大相对误差 < 1% 的标准：各对照最大绝对误差为
  0.0052–0.0093，最大相对误差为 0.0438%–0.0790%。
- grad_norm 不满足严格的逐步最大误差标准：最大绝对误差为 0.0521–0.1005，最大相对误差为
  3.0164%–6.3208%，存在少量越界步（HP 单卡 47/150、FSDP4 38/500、FSDP4+CP2+EP2 43/500、
  FSDP8+CP2+EP2 48/500）。该差异模式与单卡 HP 一致，主要来自 HF 原生 FLA Triton GDN 与
  HP eager GDN 的数值差异，并非分布式切分引入的回归；C → D 引入 CP2/EP2 后 grad MAE 仅从
  0.002785 增至 0.002850（MRE 0.1887% → 0.1977%），八卡 E 组 grad MAE 为 0.003121
  （MRE 0.2114%）。
- 综合来看，loss 满足 MAE/MRE 与最大误差两类标准；grad_norm 仅满足 MAE/MRE 标准，建议以
  MAE/MRE 作为跨 GDN 后端的验收标准，或在统一 GDN 后端后再评估最大误差。

### 性能、续训和确定性

基于上述 Trainer 500 步日志（HP 单卡为 150 步 partial）可得到裁剪模型在 Ascend 910B3 上的性能结果。
稳态统计排除第 1 步 warmup；有效吞吐按实际数据 token 总数 / 总 `step_time` 计算：

| 路径 | 稳态步时 mean | 稳态中位数 | p95 | 有效吞吐 | 峰值 allocated | 峰值 reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HF 原生单卡 500 步 | 29.693s | 29.452s | 32.863s | 20.48 token/s | 6.427GB | 7.078GB |
| HP 单卡 150 步 | 32.278s | 32.110s | 33.433s | 19.43 token/s | 7.668GB | 8.289GB |
| FSDP4 四卡 500 步 | 8.960s | 8.536s | 11.975s | 67.86 token/s | 6.307GB | 6.785GB |
| FSDP4+CP2+EP2 四卡 500 步 | 18.151s | 17.324s | 21.802s | 33.51 token/s* | 5.387GB | 5.740GB |
| FSDP8+CP2+EP2 八卡 500 步 | 9.902s | 8.750s | 13.122s | 61.37 token/s* | 5.110GB | 5.668GB |

\* D/E 组使用 CP2，日志中的 `step_tokens` / `tokens_per_second` 按 2 倍 token 统计（日志显示
D 组约 66.6 token/s、E 组约 122.7 token/s）；表中已按真实数据 token 数 304240 折算。

观察：

- HP 单卡稳态步时比 HF 原生慢约 8.7%，峰值显存高约 1.2GB；主要原因是 HP GDN 走 eager 后端，
  而 HF 原生使用 FLA Triton 融合内核。
- FSDP4 四卡有效吞吐约为 HF 单卡的 3.31x（4 卡并行效率约 82.8%）。
- FSDP4+CP2+EP2 四卡稳态步时约为 FSDP4 的 2.03x，有效吞吐约为其一半，但峰值显存降低约 15%；
  在该裁剪小模型上 CP/EP 通信开销占主导。
- FSDP8+CP2+EP2 八卡稳态步时 9.902s（中位数 8.750s），有效吞吐 61.37 token/s，约为 HF 单卡的
  3.0x、四卡 D 组的 1.83x；峰值显存 5.110GB / 5.668GB，为四组最低。
- 融合算子方面，HP 日志中 `grouped_matmul`、`moe_token_permute`、`moe_token_unpermute`、
  `swiglu` 使用 `torch_npu` 后端；`causal_conv1d` 和 `gdn(zero_state)` 仍为 `native`。
  单算子耗时尚未采集，需要 msprof / torch_npu profiler 进一步分析。
- 多卡断点续训、两次同配置确定性复跑仍待验证。

## 6. 限制与后续计划

- 训练配方固定 TP=1、PP=1；默认拓扑为 FSDP8 + CP2 + EP2，修改并行度时需同步调整
  `cp_size`、`ep_size`、`dp_shard_size` 和 `edp_shard_size`。
- GDN 使用 CP2 Ulysses，K、V 头数须能被 CP 度数整除；输入长度须为 CP 度数的整数倍。
- QSA 和 PLE 通过可微 AllGather 恢复完整上下文，输入越长显存和通信开销越高；默认 8 卡拓扑适合
  小尺寸验证，完整权重所需容量要按实际设备单独评估。
- 训练使用完整未拼接序列，不支持拼接独立文档，也不支持 KV cache；MTP 仅支持 1 个草稿层且共享
  词嵌入和输出头。
- 当前沿用 GDN eager 后端，融合后端的精度和性能需单独验证；HP eager 与 HF FLA Triton 的数值差异
  会使 grad_norm 出现个别最大绝对误差越界，建议按 MAE / MRE 验收。
- 精度结果覆盖裁剪模型的直接训练循环和 Trainer 路径（单卡 HF/HP、四卡 FSDP4、四卡 FSDP4+CP2+EP2、
  八卡 FSDP8+CP2+EP2）；完整权重和大词表模型尚未验证。
- 未验证项：完整权重上的精度与性能验证、多卡断点续训、两次同配置确定性复跑、单算子融合性能分析。

遇到启动问题时，先检查可见卡数、模型目录和 processor 文件、数据 JSONL、序列长度与 CP 度数的
整除关系。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
