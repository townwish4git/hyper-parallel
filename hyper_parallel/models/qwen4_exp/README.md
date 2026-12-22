# Qwen4 Exp 训练指南

本目录提供基于 HyperParallel 公共模块族和本地 Qwen4 Exp 实现的训练入口，支持单卡和单机 8 卡训练。
训练使用 [VLM Trainer 入口](../../../scripts/train_vl.py)。下面以本地 Qwen4 Exp 配置/权重和
WikiText-103 为例，训练命令默认跑 100 步。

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

精度开发验证脚本、逐步 CSV 以及结构与模块验证资产（`validation.py`、`validation.yaml`、
`config_precision.json`）作为本地开发验证内容保存在开发工作区 `dist/qwen4_exp/`，不随代码库提交。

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

开发验证工作区中的 `dist/qwen4_exp/validation/config_precision.json` 是用于结构检查和精度对照的
8 层裁剪配置，覆盖两类注意力、PLE、MoE、视觉塔和 MTP；完整模型尺寸由运行时的
`model.config_path` 指向的本地 `config.json` 决定。主要裁剪值：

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
目录。精度验证的参考实现固定为 Transformers 5.24.1。

### 训练数据

参考 qwen3，训练数据使用 WikiText-103（`Salesforce/wikitext` 的 `wikitext-103-raw-v1` 训练集）。
将每条 `text` 记录整理为 JSONL，每行使用标准 `messages` 数组，assistant 消息为待训练文本，
最后一条消息必须为 assistant。示例：

```jsonl
{"messages":[{"role":"user","content":"Continue the following text."},{"role":"assistant","content":"WikiText-103 training text."}]}
```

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

`force_hf=True` 用于原生 Transformers 单卡基线：该路径不会应用 HyperParallel 模型族的分片与并行协议；
多卡并行训练请使用默认高性能实现。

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

结构与模块验证资产（`validation.py`、`validation.yaml`、`config_precision.json`）已作为本地开发
验证内容保存在开发工作区 `dist/qwen4_exp/validation/`，不随代码库提交；模型包不再声明
validation provider。结构与模块验证结果通过该工作区中的验证流程复现。

训练精度验证使用四条路径（Transformers 单卡、HyperParallel 单卡、FSDP4、FSDP4+CP2+EP2），
在四张 Ascend 910B3 上使用固定初始权重和固定数据完成 500 步 COCO 图文对照，整组最大绝对误差
`< 0.01` 或最大相对误差 `< 1%`：

| 对照                      |     最大绝对误差 |    最大相对误差 |  越界步数 |
| ----------------------- | ---------: | --------: | ----: |
| Transformers 单卡 → HP 单卡 | 0.00481319 | 0.059282% | 0 / 0 |
| HP 单卡 → FSDP4           | 0.00372410 | 0.052060% | 0 / 0 |
| FSDP4 → FSDP4+CP2+EP2   | 0.00507450 | 0.062624% | 0 / 0 |

改完代码结构后另做了 3 步回归与四卡 Trainer 短测，均通过。完整数据构造、合成数据 100 步结果、
复现命令、CSV 字段和适用范围见开发验证工作区中的精度验证文档（不随代码库提交）。

### 性能、续训和确定性

当前尚未提供稳态吞吐、单步耗时、峰值显存、融合算子性能和多卡断点续训/确定性复跑的验证结果；
这些项目计划在完整权重和更大步数上单独验证。

## 6. 限制与后续计划

- 训练配方固定 TP=1、PP=1；默认拓扑为 FSDP8 + CP2 + EP2，修改并行度时需同步调整
  `cp_size`、`ep_size`、`dp_shard_size` 和 `edp_shard_size`。
- GDN 使用 CP2 Ulysses，K、V 头数须能被 CP 度数整除；输入长度须为 CP 度数的整数倍。
- QSA 和 PLE 通过可微 AllGather 恢复完整上下文，输入越长显存和通信开销越高；默认 8 卡拓扑适合
  小尺寸验证，完整权重所需容量要按实际设备单独评估。
- 训练使用完整未拼接序列，不支持拼接独立文档，也不支持 KV cache；MTP 仅支持 1 个草稿层且共享
  词嵌入和输出头。
- 当前沿用 GDN eager 后端，融合后端的精度和性能需单独验证。
- 精度结果只覆盖裁剪模型的直接训练循环，不能直接外推到完整权重、完整 Trainer 或大词表模型；
  逐 step 最大误差口径与 qwen3 的平均 MAE/MRE 不同。
- 未验证项：完整权重上的精度与性能验证、多卡断点续训、两次同配置确定性复跑、稳态性能和显存。

遇到启动问题时，先检查可见卡数、模型目录和 processor 文件、数据 JSONL、序列长度与 CP 度数的
整除关系。常见问题见 [HyperParallel FAQ](../../../docs/faq.zh.md)。
