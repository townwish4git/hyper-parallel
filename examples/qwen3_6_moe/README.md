# Qwen3.6-35B-A3B训练启动教程

## 1. 实测环境

硬件：8 卡 Ascend 910B3。

| 组件 | 实测版本 |
| --- | --- |
| Python | 3.11.15 |
| CANN | 9.1.0 |
| PyTorch | 2.9.0 |
| torch-npu | 2.9.0.post6 |
| Triton-Ascend | 3.2.1 |
| Transformers | 5.13.0 |
| Tokenizers | 0.22.2 |
| Datasets | 4.0.0 |
| Hugging Face Hub | 1.22.0 |
| TorchData | 0.11.0 |
| Pandas / PyArrow | 3.0.3 / 24.0.0 |
| NumPy | 1.26.4 |
| Safetensors | 0.8.0 |
| PyYAML | 6.0.3 |
| psutil / tqdm | 7.2.2 / 4.70.0 |

高性能算子依赖 Triton-Ascend 和 torch-npu，相关软件版本需要匹配。

安装与上述实测环境一致的算子相关 Python 包：

```bash
python3 -m pip install \
  --index-url=https://repo.huaweicloud.com/repository/pypi/simple \
  torch==2.9.0 torch-npu==2.9.0.post6
python3 -m pip install \
  --index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi \
  triton-ascend==3.2.1
```

图文配置还需要 Torchvision，`AutoProcessor` 初始化其视频处理器时也会检查该依赖，
即使训练样本只有图片。对上述 PyTorch 2.9.0 环境安装对应的 CPU wheel：

```bash
python3 -m pip install --no-deps torchvision==0.24.0 \
  --index-url=https://download.pytorch.org/whl/cpu
```

版本对应关系见 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/#v290)。

## 2. 模型与数据

准备 Hugging Face 格式的 `Qwen/Qwen3.6-35B-A3B` 权重，以及 conversation JSONL 数据。每行至少包含
一个 `messages` 字段：

```json
{"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！"}]}
```

示例使用 Decif-30k conversation 数据集，通过 tokenizer 自带的 chat template 在线完成模板渲染和
tokenization。`max_seq_len` 为 4096，`micro_batch_size` 为 1，`global_batch_size` 为 8。

## 3. 单机 8 卡启动

[`launch_1node_8dies.sh`](launch_1node_8dies.sh) 使用 `torchrun` 启动 8 个进程，并接受
`--section.field=value` 形式的配置覆盖。先设置模型、tokenizer 和数据路径：

```bash
cd /path/to/hyper-parallel
source /home/chaoran/cann/cann-9.1.0/set_env.sh

export MODEL_DIR=/path/to/Qwen3.6-35B-A3B
export TRAIN_JSONL=/path/to/train.jsonl
mkdir -p outputs/qwen3_6_moe/logs
```

### FSDP

```bash
bash examples/qwen3_6_moe/launch_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path="$TRAIN_JSONL" \
  --training.train_iters=100 \
  --accelerator.cp_size=1 \
  --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=8 \
  --fsdp_config.edp_shard_size=1 \
  2>&1 | tee outputs/qwen3_6_moe/logs/fsdp.log
```

### FSDP + CP

```bash
bash examples/qwen3_6_moe/launch_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path="$TRAIN_JSONL" \
  --training.train_iters=100 \
  --accelerator.cp_size=2 \
  --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=8 \
  --fsdp_config.edp_shard_size=1 \
  2>&1 | tee outputs/qwen3_6_moe/logs/fsdp_cp.log
```

### FSDP + CP + EP

```bash
bash examples/qwen3_6_moe/launch_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path="$TRAIN_JSONL" \
  --training.train_iters=100 \
  --accelerator.cp_size=2 \
  --accelerator.ep_size=2 \
  --fsdp_config.dp_shard_size=8 \
  --fsdp_config.edp_shard_size=4 \
  2>&1 | tee outputs/qwen3_6_moe/logs/fsdp_cp_ep.log
```

不复制 expert 参数时，应满足
`ep_size × edp_shard_size = world_size / pp_size`。当前为单个 pipeline stage，因此右侧就是
`world_size`：8 卡配置使用 `ep_size=2`、`edp_shard_size=4`。

## 4. Loss 曲线对比

![Qwen3.6 MoE FSDP、CP 与 EP 的 100-step loss 曲线](loss_comparison.png)

性能与显存参考如下。步时统计使用 steps 11–100 的平均值；online 样本长度不同，单步耗时会有波动。

| 方案 | 平均 step time | 最大已分配显存 |
| --- | ---: | ---: |
| FSDP + CP + EP | 7.853 s | 45.61 GB |

## 5. 多模态单机 8 卡参考

[`launch_vlm_1node_8dies.sh`](launch_vlm_1node_8dies.sh) 加载
[`train_online_vlm.yaml`](../../hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm.yaml)。

先 source CANN 并激活安装了本仓库的 Python 环境，再运行：

```bash
python -m pip install -e .
python -m pip install pyarrow Pillow
export MODEL_DIR=/path/to/Qwen3.6-35B-A3B
bash examples/qwen3_6_moe/launch_vlm_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path=/path/to/messages.jsonl
```

## 6. 图文 MTP 联合训练

GQA 和 MLA 共用 [`train_online_vlm_mtp.yaml`](../../hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm_mtp.yaml)。
可以直接使用这份配置启动训练，也可以按以下差异修改第 5 节的
[`train_online_vlm.yaml`](../../hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm.yaml)。

### 6.1 模型

保留 `build_qwen_vlm` 入口，设置 `use_mtp: true` 构建 MTP 层。省略该字段时默认关闭 MTP。

```diff
 model:
   _target_: hyper_parallel.models.qwen3_5_moe.adapter.vlm.build_qwen_vlm
+  use_mtp: true
   pretrained_model_name_or_path: /path/to/model
```

MTP 层沿用主干的全注意力结构，使用独立权重。

### 6.2 数据与损失

沿用原有的图文样本、`dataset` 和 `AutoProcessorTransform`，无需在数据中预生成 MTP 标签。
在 `dataloader.get_batch` 下增加 `runtime_input_adapter`，让它在 CP 切分前按完整序列生成预测目标。

```diff
   get_batch:
     _target_: hyper_parallel.models.qwen3_5_moe.vlm_cp.QwenVLMParallelBatch
     sequence_alignment: 128
+    runtime_input_adapter:
+      _target_: hyper_parallel.models.qwen3_5_moe.adapter.mtp_data.QwenMTPRuntime
+      depth: 1
+      labels_are_shifted: false
```

- `depth: 1` 对应示例权重中的一层 MTP。在位置 `t`，主干预测 `t+1`，MTP 预测 `t+2`。
  被屏蔽或越过序列末尾的目标用 `-100` 忽略。
- `labels_are_shifted: false` 表示图文标签尚未移位。请显式设置为 `false`，
  否则适配器默认按已移位标签处理，图文训练会在初始化时报错。

在原有 `loss_fn` 下增加正数权重 `mtp_loss_weight`。主任务和 MTP 分别按有效目标数求平均，
示例中的总损失为 `主损失 + 0.3 × MTP 辅助损失`。

```diff
 loss_fn:
   _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
   chunk_size: 1024
+  mtp_loss_weight: 0.3
```

### 6.3 并行与算子替换

保持原有 `accelerator` 和 `fsdp_config` 不变。以下修改都在 `plan_overrides` 列表中，保留主干的所有规则。

**所有使用 GroupedExperts 的场景（含纯 FSDP）**：扩展已有的专家替换规则，让 MTP 和主干使用相同的专家实现。
这条规则不依赖 EP。纯 FSDP 无需额外替换 MTP 的 `forward`。

```diff
-  - match: "model.language_model.layers.*.mlp.experts"
+  - match: ["model.language_model.layers.*.mlp.experts", "mtp.layers.*.mlp.experts"]
     replace:
       kind: module
       source_type: transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeExperts
       exact_type: true
       implementation:
         _target_: hyper_parallel.components.modules.GroupedExperts
```

**启用 EP 或 CP 时**，在列表末尾追加以下两条条件规则。可以在同一份配置里保留两条规则，
运行时按并行策略分别生效。

- EP（`ep_size > 1`）替换 MTP 的 `mlp.forward`，让 MoE 按专家并行策略分发和计算 token。
- CP（`cp_size > 1`）替换 MTP 的 `self_attn.forward`，使用 Ulysses 上下文并行。
  MTP 只使用全注意力，无需为它添加主干的 `linear_attn` 规则。
- FSDP + CP + EP 同时使用两条规则，示例中 `cp_size` 和 `ep_size` 均为 2。

```diff
   - match: "model.language_model.layers.*.self_attn.forward"
     when: cp
     replace:
       kind: method
       implementation: hyper_parallel.distributed.context_parallel.wrappers.sdpa_hf_ulysses_cp_wrapper
+  - match: "mtp.layers.*.mlp.forward"
+    when: ep
+    replace:
+      kind: method
+      implementation:
+        _target_: hyper_parallel.models.qwen3_5_moe.adapter.distributed.expert_parallel.qwen3_5_moe_ep_compute_fn
+        use_grouped_gemm: true
+  - match: "mtp.layers.*.self_attn.forward"
+    when: cp
+    replace:
+      kind: method
+      implementation: hyper_parallel.distributed.context_parallel.wrappers.sdpa_hf_ulysses_cp_wrapper
```

### 6.4 单机 8 卡启动

```bash
export MODEL_DIR=/path/to/model
CONFIG_FILE=hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm_mtp.yaml \
bash examples/qwen3_6_moe/launch_vlm_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path=/path/to/messages.jsonl
```
