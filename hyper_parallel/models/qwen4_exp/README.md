# Qwen4 Exp 并行训练指南

对照实现为 Transformers 5.24.1
的 `transformers.models.qwen4_exp`。该版本超出本仓库默认的 Transformers 版本范围，建议用独立环境。
本次重构也在仓库支持的 Transformers 5.19.0 上验证了模型接口及权重往返。
仅在实际加载模型时导入对应的 Transformers 模块。

## 目录结构

| 入口 | 职责 |
| --- | --- |
| [modeling_qwen4_exp.py](modeling_qwen4_exp.py) | 组装视觉塔、文本解码器、输出头和可选 MTP |
| [qwen4_exp_spec.py](qwen4_exp_spec.py) | 注册模型，声明布局、物化和验证入口 |
| [components/](components/) | 模型专属的注意力、路由、视觉、MTP、权重转换与批处理 |
| [recipes/train.yaml](recipes/train.yaml) | 四卡 FSDP4 + CP2 + EP2 训练 |
| [validation.py](validation.py) 与 [recipes/validation.yaml](recipes/validation.yaml) | 离线结构、主干与 MTP 对照 |
| [precision.md](precision.md) 与 [recipes/](recipes/) | 裁剪配置、数据准备、逐步训练及误差比较 |

## 模型边界

从 `hyper_parallel.models.qwen4_exp` 导入同名的 Qwen4ExpPreTrainedModel、Qwen4ExpVisionModel、
Qwen4ExpTextModel、Qwen4ExpModel、Qwen4ExpForCausalLM 和 Qwen4ExpForConditionalGeneration。
保留 HF 参数顺序、关键字、结构化输出和元组返回。训练使用完整序列，关闭 KV cache。
传入非空缓存或显式开启缓存会报错。多模态注册键为 `qwen4_exp`，保留已有 `qwen4_exp_text` 的纯文本配方和注册。
两种架构的前缀相同，注册查找必须与导入顺序无关。

- `modeling_qwen4_exp.py` 负责构造模型树。复用 HF 的视觉编码、媒体融合、RoPE、残差混合、
  路由、共享专家、语言模型头和标准损失。训练特有的单层 MTP 用混合前的残差流和下一词嵌入预测下下词。
  默认沿用 HF 损失，配方显式开启 MTP。草稿分支共享词嵌入及输出头，屏蔽 -100 标签。
- `components/` 保存模型特有的历史依赖、视觉整块投影、MTP 和输入约定。
  公共 GatedDeltaNet 负责序列与头的交换，GroupedExperts 负责专家分发与合并。
  在 Ascend 上调用融合专家算子，在 CPU 上以可微 Torch 运算校验输出和梯度。
  保留原生权重名。GDN 投影和卷积由组件的可逆 QKV 转换处理，避免覆盖同名 HF 类的全局映射。
  PLE 的哈希参数随 checkpoint 保留，非持久 RoPE buffer 在 meta 物化后重建。
- `qwen4_exp_spec.py` 声明延迟注册、布局和物化。将各子树的固定布局下沉到模型，
  让 [训练配方](recipes/train.yaml) 只表达训练策略、数据和资源。
  沿用现有 Trainer、数据集和 AdamW。

## 构造和权重布局

[模型入口](modeling_qwen4_exp.py)直接创建训练模块。
单卡调用模型类、通过 HyperAutoModel 注册表构造、从 Trainer 配方构造三条路径都使用相同的计算定义。
Trainer 配方通过 `model_factory` 在构造时传入拓扑。注册表路径由框架解析模块族，模型在物化时为文本和 MTP 绑定序列上下文。
模型 spec 不提供模块替换，配方不包含方法替换。

- [GDN](components/gated_delta_net.py) 复用公共 GDN 的布局、校验和通信。
  构造时由 ModuleFamily 选择本地或 Ulysses 实现。两者复用 HF 创建的参数和输出门控归一化层，
  激活函数取 `output_gate_type`，未指定时回退到 `hidden_act`。仅在本地递推前将 Q、K 转为 FP32，
  输出恢复输入类型，通信不额外升精度。
- [视觉塔](components/vision.py) 在创建 PatchEmbed 时直接创建整块投影。
  仍由 HF 执行 patch 重排、视觉块和合并层，保留原来的五维卷积参数。
- [权重转换](components/checkpoint.py) 复用 Transformers 的专家和
  PLE 分片规则，另外对 GDN 的 `in_proj_qkv.weight` 和 `conv1d.weight` 做可逆的行排列。
  HF 检查点按 Q、K、V 分段，训练参数按 K 头分组。
  `from_pretrained`、HyperParallel 加载器及 `save_pretrained` 使用模型实例声明的双向转换。
  直接调用 Torch 的 `state_dict()` 得到训练布局，手工导入 HF 字典时须先调用 `convert_gdn_state`。
  原生 Transformers 的全局转换注册表保持不变。

## 公共组件审查

对照上游 `654449c7`，`hyper_parallel/components/` 没有改动。下表列出初版曾涉及的公共接口及处理结果。

| 组件 | 原始需求 | 当前实现 |
| --- | --- | --- |
| GroupedExperts | 在无 Ascend 扩展的环境中运行分组矩阵乘和路由 | 上游已通过 OpSelect 支持原生 Torch，删除重复的算子文件。[moe.py](components/moe.py) 在 CPU BF16 下按 HF 专家顺序累加，复用公共分组矩阵乘、EP 通信与设备算子 |
| GatedDeltaNet | Qwen4 支持 sigmoid 输出门，通用实现默认使用 SiLU | [gated_delta_net.py](components/gated_delta_net.py) 在构造时复用现有参数接收接口，避免改变其他模型的归一化或创建两套参数 |
| HF 权重转换 | 识别自定义模型的专家、PLE 和 GDN 权重布局 | 由模型提供规则，在模型构造阶段传给现有加载器，保留公共转换函数和 Transformers 全局注册表 |

第一阶段已在 [registry.py](../registry.py) 区分共享 `Qwen4Exp` 前缀的文本和多模态注册。
从 adapter 迁移到直接构造时，公共构建与加载流程保持不变。

[模型权重转换](components/checkpoint.py) 保留类级 `config_class` 供 Transformers 加载配置。
模型实例将 `config_class` 设为 `None`，让 HyperParallel 使用实例声明的 `_weight_conversions`。
需要配置类型时使用 `type(model.config)`。底层加载器使用 `weights_mapping=model_weight_mapping(model)`。

## 四进程配方与张量归属

| 子树 | 数据及并行方式 |
| --- | --- |
| 视觉塔、合并层和媒体插入 | CP 组内各自处理完整图像和视频，FSDP 分片参数。完整 patch 使用等价线性投影，保留五维卷积权重 |
| 词嵌入和位置 | 全局输入和未移位标签。完成媒体插入和位置计算后沿序列连续切片 |
| GDN | CP2 Ulysses。K、V 头数均须能被 CP 度数整除，padding mask 与本地 token 同步切片 |
| QSA、PLE | 可微 AllGather 恢复完整上下文，沿原查询区间切回。保留 HF 的索引、因果掩码、哈希和卷积语义 |
| MoE | 本地 token 用 HF 路由，EP2 负责专家轴，专家数据并行分片度为 2。共享专家与路由在 CP 上复制 |
| 最终混合、输出头、MTP | 混合后恢复全序列，按需恢复诊断输出。主损失和草稿损失各自按有效标签计算 |

默认四卡，普通参数 FSDP4，CP2 与 EP2 叠加，TP 和 PP 均为 1。输入长度须为 CP 度数的倍数。
不支持拼接独立文档。全量 QSA 和 PLE 历史会增加显存和通信开销，四卡拓扑用于小尺寸验证，
完整权重所需容量要按实际设备单独评估。

## 从仓库根目录启动

配方用本地 HF 配置随机初始化权重，适合从头训练。模型类也支持按 HF 格式保存和重载。
四卡短测使用 Python 3.11、PyTorch 2.9.0、torch_npu 2.9.0、torchvision 0.24.0、
Transformers 5.24.1 和 CANN 8.5.0。请在已配好 Ascend 和项目依赖的独立环境里安装对应版本，
用 `python -m pip install --no-deps -e .` 指向本工作树，防止默认版本约束降级 Transformers。

`MODEL_DIR` 应包含 config.json、processor、分词器和聊天模板。将 `DATA` 指向 JSONL。
每行使用标准 `messages` 数组，用户消息的 `content` 包含图片路径和文本，最后一条消息为助手回复。
每个样本需有可监督的回复，编码后不能超过 `max_seq_len`。默认单卡微批量为 1，全局批量为 4，
每步累积两次。用命令行覆盖资源目录时同时指定模型和 processor 两个路径。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 --module scripts.train_vl \
  hyper_parallel/models/qwen4_exp/recipes/train.yaml \
  --model.config_path="$MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path="$DATA"
```

配方要求单层 MTP 和共享词嵌入。仅训练主模型时追加 `--model.mtp_loss_weight=0.0`。
本次沿用 GDN eager 后端，融合后端的精度和性能需单独验证。
文本和图像先走原生 processor，批处理类将全局输入交给模型，HF 损失内部完成一次标签移位。

## 验证与边界

从仓库根目录运行以下命令。结构检查和模块对照默认使用[八层配置](recipes/config_precision.json)，
无需下载权重。每个精度使用独立的输出目录。

```bash
M=hyper_parallel/models/qwen4_exp
V=$(mktemp -d)
for dtype in float32 bfloat16; do
  python -m hyper_parallel.tools.model_integration check --manifest "$M/recipes/validation.yaml" --output-dir "$V/$dtype"
  python -m hyper_parallel.tools.model_integration parity --manifest "$M/recipes/validation.yaml" --output-dir "$V/$dtype" --dtype "$dtype"
done
```

- [小模型配置](../../../tests/ut/auto_models/models/qwen4_exp/tiny_config.json) 覆盖三层解码器、两类注意力、
  PLE、16 个专家和视觉塔。直接模型与同权重 HF 对照 logits、辅助损失和逐参数梯度。
  配方物化后的主干及草稿模块分别通过 FP32 和 BF16 数值对照。草稿使用独立组装的 HF 子模块作参考。
- 用两个 Gloo 进程分别执行 CP2、EP2 和 CP2+EP2。纯文本和图文共六组用例，
  比对同权重单进程的输出及重建后的参数梯度。
- 用 HF 从头初始化并保存小模型，分别经 HyperParallel 的 DCP 和 legacy 加载器读入、导出，
  再用原生 HF 读取。两种路径的 108 个状态张量均逐项相等。另测从 HP 随机初始化后直接导出。
- 2026-12-16 在 t131 的四张 Ascend 910B3 上执行同一配方，使用小模型、合成图文对话和测试词表。
  将长度、步数分别设为 16 和 3，开启 `monitor.enabled` 与 `monitor.local_loss`。
  确认解析后的 `plan_overrides` 为空，MTP 权重为 0.1，学习率固定为 1e-5。
  四个 rank 均完成三步，每个微批次有 8 个监督 token，同一 CP 组的局部损失一致。
  按[Trainer 诊断指南](../../../docs/trainer_monitor_diagnostics.md)核对输入、损失、梯度范数和优化器步数。

| 更新步 | 全局 loss | 裁剪前梯度范数 |
| --- | ---: | ---: |
| 1 | 6.90235 | 2.47638 |
| 2 | 6.89771 | 2.47475 |
| 3 | 6.89293 | 2.46047 |

上述三步从随机初始化开始，检查 Trainer、并行配方和 MTP 能否协同训练。更改 GDN 的构造顺序
会改变相同随机种子下的初始权重，跨版本比较应加载同一份权重。
[真实图文 500 步精度对照](precision.md)使用固定初始权重和独立训练循环，关闭 MTP。
未验证完整预训练权重、多卡断点续训及稳态吞吐。
