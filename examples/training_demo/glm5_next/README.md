# GLM-5.3-Flash training on Ascend A5

This recipe starts the 371,822,658-parameter crop through the standard VLM Trainer.
The crop preserves 34 KDA blocks, 11 indexed attention blocks, the additional MTP
block, the 24-block vision tower, four mHC streams and all 288 routed experts.
The official tokenizer and processor are shared with the released model.
[Crop configuration](config_a5.json) · [Z.ai release](https://huggingface.co/zai-org/GLM-5.3-Flash)

Use Transformers 5.24.1 or a compatible release with native `glm5_next` support.
For single-device inference, import `Glm5NextForConditionalGeneration` directly
from `transformers`. The HyperParallel class of the same name in
`hyper_parallel.models.glm5_next.modeling_glm5_next` adds the checkpoint's MTP
layer to the Transformers decoder and vision tower. Its standard labeled call
returns the Hugging Face output with MTP included in the training loss.

The recipe selects packed KDA and NoPE/KPool attention for the decoder and MTP.
It defaults to the native packed convolution and KDA operators for compatibility
with standard Ascend Python environments.
For CP, it also selects the pre-fusion token gather. The same recipe selects
GroupedExperts from HyperParallel components and the model's adapters for
vision patch projection, vision attention, mHC pre-mixing and clamped SwiGLU.
The patch projection applies the original Conv3d weights to the flattened
patches to avoid a Conv3d backward failure on Ascend 910B3 with CANN 8.5.
The recipe also selects native weighted token restoration for GroupedExperts
to avoid non-finite gradients from fused token unpermutation on the same stack.
Residual updates use the Transformers decoder's post-mixing.
Supply a local processor directory with the tokenizer payload, and a JSONL file
of `messages` records that end in an assistant reply. Image and video blocks
may refer to local files. The preparation command resolves paths relative to
the source JSONL and uses the native HF processor for images, videos and text.

```bash
python examples/training_demo/glm5_next/prepare_replay.py \
  --input /path/to/train.jsonl \
  --processor /path/to/GLM-5.3-Flash \
  --output /path/to/replay.safetensors \
  --documents-per-record 3 \
  --repeat 24
```

For a decoder with four tokens per KPool, independent document boundaries are
kept even if a pool crosses the CP cut. To launch the fixed replay, run from the
repository root. The recipe initializes in FP32, uses BF16 FSDP parameters,
reduces gradients in FP32 and enables FP32 optimizer main parameters.
With two packed records, repeating them 24 times supplies batches for the
default 12 steps at global batch size four.

```bash
HCCL_DETERMINISTIC=true torchrun --standalone --nproc_per_node=1 \
  --module scripts.train_vl hyper_parallel/models/glm5_next/recipes/train_a5.yaml \
  --dataset.data_path=/path/to/replay.safetensors \
  --dataset.model_assets.pretrained_model_name_or_path=/path/to/GLM-5.3-Flash \
  --checkpoint.checkpoint_dir=/path/to/run
```

| Topology | Processes | Trainer overrides |
| --- | --- | --- |
| Single device | 1 | Recipe defaults |
| CP2 | 2 | `--accelerator.cp_size=2 --fsdp_config.dp_shard_size=2` |
| EP2 | 2 | `--accelerator.ep_size=2 --fsdp_config.dp_shard_size=2` |
| CP2 × EP2 | 4 | `--accelerator.cp_size=2 --accelerator.ep_size=2 --fsdp_config.dp_shard_size=4 --fsdp_config.edp_shard_size=2` |

To save a continuation point, set `--checkpoint.save_steps=2` and keep the same
training and scheduler limits in the prepare and restore launches. Restore from
the written step directory with `--checkpoint.restore_from=/path/to/global_step_2`.
Keep `restore_dataloader_state` enabled for a true continuation. Copy the
[Trainer recipe](../../../hyper_parallel/models/glm5_next/recipes/train_a5.yaml)
with concrete data and asset paths before running it.

For Online SFT, replace the three dataset targets with
`hyper_parallel.data.omni.build_dataset.build_online_omni_mapping_dataset`,
`hyper_parallel.data.omni.omni_transform.build_auto_processor` and
`hyper_parallel.data.omni.omni_transform.AutoProcessorTransform` respectively.
Point `dataset.data_path` to the JSONL and set
`dataset.model_assets.local_files_only: true`. The same model, media fusion and
target alignment run for both dataset sources.

## Training objectives

- Main LM predicts the next token. The separate MTP layer uses the next
  position's media-fused embedding and predicts two tokens ahead through the
  same vocabulary projection. Label shifting never crosses document boundaries.
- The recipe replaces NoPE in the text decoder and MTP with the public
  `KPoolSparseAttention` family. Its `indexer_loss_coeff` defaults to `0.01`
  in this recipe. Set it to zero to disable indexer distillation. The module
  distills the selected complete pools and injects the KL gradient during
  backward. The reported LM and MTP losses are the two cross-entropies.
- The mixed decoder passes global `cu_seq_lens` to both attention types. KDA
  resets convolution and recurrence at document boundaries. KPool uses the
  same boundaries and skips padding via `document_lengths`.

Trainer weights the LM and MTP loss by valid input tokens. With CP, the loss
adapter sums the contributions before token weighting so the injected KL
follows the full sample weight, even when a rank has only padding. The recipe
selects native pooled indexer, block sparse attention and KL backends.
The [indexed-only demo](train_sparse_offline.yaml) uses the HF inference
architecture and its own Trainer configuration.

For pretrained-weight validation with the DCP loader, use a local copy of the
[official BF16 checkpoint](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16).
Set `--model.config_path=null` and
`--model.checkpoint_path=/path/to/GLM-5.3-Flash-BF16`.
The crop validates training and structure at reduced width.
