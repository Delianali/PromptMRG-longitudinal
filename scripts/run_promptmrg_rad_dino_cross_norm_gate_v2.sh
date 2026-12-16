#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 || ! $1 =~ ^[0-9]+$ || ! ${3:-longitudinal} =~ ^(longitudinal|original)$ ]]; then
    echo "Usage: bash $0 GPU_INDEX OUTPUT_DIRECTORY [longitudinal|original] [RAD_DINO_PATH]" >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f "$repo/../REVTAF/scripts/_load_local_paths.sh" ]]; then
    REVTAF_ENV_FILE="${REVTAF_ENV_FILE:-$repo/../REVTAF/configs/local_paths.env}" \
        source "$repo/../REVTAF/scripts/_load_local_paths.sh"
fi

gpu=$1
output=$(realpath -m -- "$2")
experiment="${3:-longitudinal}"
rad_dino_path="${4:-$repo/checkpoints/microsoft/rad-dino}"
python="${PROMPTMRG_PYTHON:-${REVTAF_PYTHON:-python}}"
runtime="${PROMPTMRG_RUNTIME:-$repo/../tmp/promptmrg-runtime}"
batch_size="${BATCH_SIZE:-18}"
master_port="${MASTER_PORT:-$((29860 + gpu))}"
visual_cfg_path="$repo/configs/rad_dino_518.json"
pred_prompt_start_epoch="${PRED_PROMPT_START_EPOCH:-0}"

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

for file in "$annotations" "$visual_cfg_path" \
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

extra_args=()
prompt_desc=""
if (( pred_prompt_start_epoch > 0 )); then
    extra_args+=(--pred_prompt_start_epoch "$pred_prompt_start_epoch")
    prompt_desc=", pred_prompt_start_epoch=$pred_prompt_start_epoch"
fi

echo "Starting PromptMRG + RAD-DINO Cross-Norm-Gate-v2 (518, CLIP, layers=8,9,10,11) [$experiment] on GPU $gpu (port $master_port, batch_size=$batch_size$prompt_desc)"
"$python" -m torch.distributed.run --standalone --nproc_per_node=1 --master_port "$master_port" main_train.py \
    --image_dir "$repo/data/mimic_cxr/images" --ann_path "$annotations" --dataset_name mimic_cxr \
    --retrieval_source clip \
    --visual_backbone_config "$visual_cfg_path" \
    --rad_dino_path "$rad_dino_path" \
    --cross_attn_lr_mult 5.0 \
    --cross_norm_gate \
    --cross_norm_gate_min 0.10 \
    --cross_norm_gate_max 0.50 \
    --cross_norm_gate_init 0.15 \
    --cross_norm_gate_lr_mult 10.0 \
    --cross_norm_gate_layers 8,9,10,11 \
    --gen_max_len 150 --gen_min_len 100 --batch_size "$batch_size" --epochs 6 \
    --seed 456789 --init_lr 5e-5 --min_lr 5e-6 --warmup_lr 5e-7 --weight_decay 0.05 \
    --warmup_steps 2000 --cls_weight 4 --clip_k 21 --beam_size 3 \
    --monitor_metric ce_f1 --save_dir "$output/$experiment" "${extra_args[@]}" \
    > "$output/$experiment.log" 2>&1
"$python" "$repo/scripts/summarize_promptmrg_baseline.py" "$output/$experiment.log" "$output/$experiment.best.json"
