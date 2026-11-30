#!/usr/bin/env bash
# Baseline R0/R1 multimodal SFT. Supply converted JSONL and a local model explicitly.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/wm_env.sh"
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then dry_run=true; shift; fi
: "${MODEL_DIR:?Set MODEL_DIR to the local Qwen3.5-9B model directory}"
: "${TRAIN_JSONL:?Set TRAIN_JSONL to converted Swift training JSONL}"
: "${VAL_JSONL:?Set VAL_JSONL to an episode-disjoint validation JSONL}"
for file in "$MODEL_DIR/config.json" "$TRAIN_JSONL" "$VAL_JSONL"; do
    [[ -s "$file" ]] || { echo "Missing or empty: $file" >&2; exit 1; }
done
# Convert before cd into the source checkout; preserve paths containing spaces.
MODEL_DIR=$(realpath "$MODEL_DIR")
TRAIN_JSONL=$(realpath "$TRAIN_JSONL")
VAL_JSONL=$(realpath "$VAL_JSONL")
if [[ "$TRAIN_JSONL" == "$VAL_JSONL" || "$TRAIN_JSONL" -ef "$VAL_JSONL" ]]; then
    echo 'TRAIN_JSONL and VAL_JSONL must be separate episode-disjoint splits.' >&2
    exit 1
fi
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-512}"
output_dir="${OUTPUT_DIR:-$WM_RUNTIME/outputs/fineart-$(date -u +%Y%m%dT%H%M%SZ)}"
args=(sft --model "$MODEL_DIR" --model_type qwen3_5 --template qwen3_5
    --dataset "$TRAIN_JSONL" --val_dataset "$VAL_JSONL" --split_dataset_ratio 0
    --tuner_type lora --lora_rank 16 --lora_alpha 32 --target_modules all-linear
    --freeze_vit true --freeze_aligner true --torch_dtype bfloat16 --attn_impl sdpa
    --add_non_thinking_prefix true
    --max_length 4096 --learning_rate 1e-4 --num_train_epochs 1
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1
    --gradient_accumulation_steps 8 --gradient_checkpointing true
    --warmup_ratio 0.03 --logging_steps 10 --eval_steps 100 --save_steps 100
    --save_total_limit 2 --dataloader_num_workers 4 --dataset_num_proc 4
    --report_to tensorboard --seed 42 --output_dir "$output_dir")
if [[ -n "${DEEPSPEED:-}" ]]; then args+=(--deepspeed "$DEEPSPEED"); fi
args+=("$@")
if $dry_run; then
    printf 'NPROC_PER_NODE=%q ' "$NPROC_PER_NODE"
    printf '%q ' "$WM_ROOT/scripts/run_swift.sh" "${args[@]}"
    printf '\n'
    exit 0
fi
python "$WM_ROOT/scripts/check_swift_env.py" --gpu
exec bash "$WM_ROOT/scripts/run_swift.sh" "${args[@]}"
