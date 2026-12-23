#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$REPO_ROOT"

mode=""
recipe="${QWEN4_EXP_RECIPE:-qwen4_exp.yaml}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --single)
            mode=single
            shift
            ;;
        --distributed)
            mode=distributed
            shift
            ;;
        --cropped)
            recipe="qwen4_exp_cropped.yaml"
            shift
            ;;
        *)
            break
            ;;
    esac
done
case "$mode" in
    single)
        nproc="${NPROC_PER_NODE:-1}"
        parallel_args=(--accelerator.cp_size=1 --accelerator.ep_size=1
                       --fsdp_config.dp_shard_size=1 --fsdp_config.edp_shard_size=1)
        ;;
    distributed)
        nproc="${NPROC_PER_NODE:-8}"
        parallel_args=()
        ;;
    *)
        echo "Usage: $0 --single|--distributed [--cropped] [--field=value ...]" >&2
        exit 2
        ;;
esac

export HCCL_DETERMINISTIC="${HCCL_DETERMINISTIC:-true}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

model_dir="${QWEN4_EXP_MODEL_DIR:-${MODEL_DIR:-}}"
weights_path="${QWEN4_EXP_WEIGHTS:-}"
data_path="${QWEN4_EXP_DATA:-${DATA:-}}"
overrides=()
if [[ -n "$model_dir" ]]; then
    overrides+=(--model.config_path="$model_dir"
                --dataset.model_assets.pretrained_model_name_or_path="$model_dir")
fi
if [[ -n "$weights_path" && "$recipe" != "qwen4_exp_cropped.yaml" ]]; then
    overrides+=(--model.pretrained_model_name_or_path="$weights_path")
fi
if [[ -n "$data_path" ]]; then
    overrides+=(--dataset.data_path="$data_path")
fi

exec torchrun --standalone --nproc_per_node="$nproc" \
    scripts/train_vl.py "$SCRIPT_DIR/$recipe" "${parallel_args[@]}" "${overrides[@]}" "$@"
