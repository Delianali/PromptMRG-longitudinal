#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^[0-9]+$ || ! ${3:-longitudinal} =~ ^(both|original|longitudinal)$ ]]; then
    echo "Usage: bash $0 GPU_INDEX OUTPUT_DIRECTORY [longitudinal|original|both]" >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f "$repo/../REVTAF/scripts/_load_local_paths.sh" ]]; then
    REVTAF_ENV_FILE="${REVTAF_ENV_FILE:-$repo/../REVTAF/configs/local_paths.env}" \
        source "$repo/../REVTAF/scripts/_load_local_paths.sh"
fi

gpu=$1
output=$(realpath -m -- "$2")
python="${PROMPTMRG_PYTHON:-${REVTAF_PYTHON:-python}}"
runtime="${PROMPTMRG_RUNTIME:-$repo/../tmp/promptmrg-runtime}"
master_port="${MASTER_PORT:-$((29800 + gpu))}"

export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
if [[ -d "$runtime" ]]; then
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
for file in data/mimic_cxr/mimic_annotation_promptmrg.json \
    data/mimic_cxr/annotations/mimic_annotation_promptmrg_longitudinal.json \
    data/mimic_cxr/clip_text_features.json data/mimic_cxr/base_probs.json \
    bert-base-uncased/pytorch_model.bin checkpoints/stanford/chexbert/chexbert.pth; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done

"$python" -c 'import torch; assert torch.cuda.device_count() == 1, "Expected one visible GPU"; print(torch.cuda.get_device_name(0))'
experiments=(original longitudinal)
if [[ ${3:-longitudinal} != both ]]; then
    experiments=("${3:-longitudinal}")
fi
mkdir -p -- "$output"

for experiment in "${experiments[@]}"; do
    if [[ -e "$output/$experiment.log" || -e "$output/$experiment" ]]; then
        echo "Output already exists for $experiment" >&2
        exit 1
    fi
    if [[ $experiment == original ]]; then
        annotations="$repo/data/mimic_cxr/mimic_annotation_promptmrg.json"
    else
        annotations="$repo/data/mimic_cxr/annotations/mimic_annotation_promptmrg_longitudinal.json"
    fi
    echo "Starting PromptMRG (ResNet-101, CLIP) [$experiment] on GPU $gpu (port $master_port)"
    "$python" -m torch.distributed.run --standalone --nproc_per_node=1 --master_port "$master_port" main_train.py \
        --image_dir "$repo/data/mimic_cxr/images" --ann_path "$annotations" --dataset_name mimic_cxr \
        --gen_max_len 150 --gen_min_len 100 --batch_size 16 --epochs 6 \
        --seed 456789 --init_lr 5e-5 --min_lr 5e-6 --warmup_lr 5e-7 --weight_decay 0.05 \
        --warmup_steps 2000 --cls_weight 4 --clip_k 21 --beam_size 3 \
        --monitor_metric ce_f1 --save_dir "$output/$experiment" \
        > "$output/$experiment.log" 2>&1
    "$python" "$repo/scripts/summarize_promptmrg_baseline.py" "$output/$experiment.log" "$output/$experiment.best.json"
done
