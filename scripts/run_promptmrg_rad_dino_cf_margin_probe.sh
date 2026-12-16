#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 || ! $1 =~ ^[0-9]+$ || ! $3 =~ ^(cross_lr5x|cross_norm_gate_v1)$ || ! ${4:-longitudinal} =~ ^(longitudinal|original)$ ]]; then
    echo "Usage: bash $0 GPU_INDEX OUTPUT_DIRECTORY BASE_VARIANT [longitudinal|original] [RAD_DINO_PATH]" >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f "$repo/../REVTAF/scripts/_load_local_paths.sh" ]]; then
    REVTAF_ENV_FILE="${REVTAF_ENV_FILE:-$repo/../REVTAF/configs/local_paths.env}" \
        source "$repo/../REVTAF/scripts/_load_local_paths.sh"
fi

gpu=$1
output=$(realpath -m -- "$2")
base_variant=$3
experiment="${4:-longitudinal}"
rad_dino_path="${5:-$repo/checkpoints/microsoft/rad-dino}"
python="${PROMPTMRG_PYTHON:-${REVTAF_PYTHON:-python}}"
runtime="${PROMPTMRG_RUNTIME:-$repo/../tmp/promptmrg-runtime}"
batch_size="${BATCH_SIZE:-18}"
epochs="${EPOCHS:-2}"
master_port="${MASTER_PORT:-$((29870 + gpu))}"
visual_cfg_path="$repo/configs/rad_dino_518.json"

cf_margin_weight="${CF_MARGIN_WEIGHT:-0.5}"
cf_margin="${CF_MARGIN:-0.5}"
cf_token_scope="${CF_TOKEN_SCOPE:-laterality_disease}"

export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
if ! "$python" -c 'import torch, timm, safetensors' >/dev/null 2>&1 && [[ -d "$runtime" ]]; then
    export PYTHONPATH="$runtime/hub:$runtime/deps:$runtime/support${PYTHONPATH:+:$PYTHONPATH}"
fi
nccl_lib="$runtime/nccl/nvidia/nccl/lib/libnccl.so.2"
if [[ -r "$nccl_lib" ]]; then
    export LD_PRELOAD="$nccl_lib${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

cd "$repo"
if [[ $experiment == original ]]; then
    annotations="$repo/data/mimic_cxr/mimic_annotation_promptmrg.json"
else
    annotations="$repo/data/mimic_cxr/annotations/mimic_annotation_promptmrg_longitudinal.json"
fi

variant_args=()
if [[ $base_variant == cross_lr5x ]]; then
    pretrained_ckpt="$repo/results/promptmrg_rad_dino_cross_lr5x_2026-12-14/$experiment/model_best.pth"
else
    pretrained_ckpt="$repo/results/promptmrg_rad_dino_cross_norm_gate_v1_2026-12-15/$experiment/model_best.pth"
    variant_args+=(
        --cross_norm_gate
        --cross_norm_gate_min 0.05
        --cross_norm_gate_max 0.50
        --cross_norm_gate_init 0.10
        --cross_norm_gate_lr_mult 10.0
        --cross_norm_gate_layers all
    )
fi

for file in "$annotations" "$visual_cfg_path" "$pretrained_ckpt" \
    data/mimic_cxr/clip_text_features.json data/mimic_cxr/base_probs.json \
    bert-base-uncased/pytorch_model.bin checkpoints/stanford/chexbert/chexbert.pth; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
[[ -e "$rad_dino_path" ]] || { echo "Missing RAD-DINO path: $rad_dino_path" >&2; exit 1; }

"$python" -c 'import torch, timm, safetensors; assert torch.cuda.device_count() == 1, "Expected one visible GPU"; print(torch.cuda.get_device_name(0))'
mkdir -p -- "$output"
if [[ -e "$output/$experiment.log" || -e "$output/$experiment" ]]; then
    echo "Output already exists for $experiment in $output" >&2
    exit 1
fi

echo "Starting PromptMRG + RAD-DINO CF-Margin Probe ($base_variant) [$experiment] on GPU $gpu (port $master_port, batch_size=$batch_size, epochs=$epochs, cf_w=$cf_margin_weight, margin=$cf_margin, scope=$cf_token_scope)"
"$python" -m torch.distributed.run --standalone --nproc_per_node=1 --master_port "$master_port" main_train.py \
    --image_dir "$repo/data/mimic_cxr/images" --ann_path "$annotations" --dataset_name mimic_cxr \
    --retrieval_source clip \
    --visual_backbone_config "$visual_cfg_path" \
    --rad_dino_path "$rad_dino_path" \
    --load_pretrained "$pretrained_ckpt" \
    --cross_attn_lr_mult 5.0 \
    --cross_attn_min_lr 2.5e-5 \
    --cf_margin_weight "$cf_margin_weight" \
    --cf_margin "$cf_margin" \
    --cf_token_scope "$cf_token_scope" \
    --gen_max_len 150 --gen_min_len 100 --batch_size "$batch_size" --epochs "$epochs" \
    --seed 456789 --init_lr 2e-5 --min_lr 5e-6 --warmup_lr 1e-6 --weight_decay 0.05 \
    --warmup_steps 300 --cls_weight 4 --clip_k 21 --beam_size 3 \
    --monitor_metric ce_f1 --save_dir "$output/$experiment" "${variant_args[@]}" \
    > "$output/$experiment.log" 2>&1
"$python" "$repo/scripts/summarize_promptmrg_baseline.py" "$output/$experiment.log" "$output/$experiment.best.json"
