#!/usr/bin/env bash
# Eight-GPU reasoning-suite evaluation with a hard 2026-09-01 10:00 deadline.
set -uo pipefail

ROOT=${PROJECT_DIR}
PY=${CONDA_DIR}/envs/verl/bin/python
OUT=${OUT:-$ROOT/results/reasoning_suite_20260901}
RAW=$OUT/raw
MANIFESTS=$OUT/manifests
SUMMARY=$OUT/summary
GPU_MEM=${GPU_MEM:-0.85}
SAFE_DEADLINE=${SAFE_DEADLINE:-2026-09-01T09:20:00+08:00}
HARD_DEADLINE=${HARD_DEADLINE:-2026-09-01T09:40:00+08:00}
START_CUTOFF=${START_CUTOFF:-2026-09-01T09:00:00+08:00}
mkdir -p "$RAW" "$MANIFESTS" "$SUMMARY" "$OUT/logs" "$RAW/math500"

export HF_HOME=${CACHE_DIR}/huggingface
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TORCH_CUDA_ARCH_LIST=12.0
export PYTHONUNBUFFERED=1

MODELS=(SFT-20k GRPO-100 PPO-100 DAPO-100)
MODEL_PATHS=(
  ${CKPT_DIR}/s1_sft_20k_v2/global_step_624/huggingface
  ${CKPT_DIR}/r2_grpo_curriculum_sft20k_n8_16k_until10/global_step_100/actor/hf_eval
  ${CKPT_DIR}/r3_ppo_curriculum_sft20k_n8_16k_100/global_step_100/actor/hf_eval
  ${CKPT_DIR}/r4_dapo_curriculum_sft20k_n8_16k_100/global_step_100/actor/hf_eval
)
DATASETS=(aime24 aime25 beyondaime hmmt25 brumo25 amc23 minervamath mmlupro_stem scibench olympiadbench)

stamp() { date '+%F %T'; }
epoch() { date -d "$1" +%s; }

if pgrep -f '[m]ain_ppo|[s]ft_trainer|[m]easure_pass_rate.py|[e]val_reasoning_suite.py' >/dev/null; then
  echo "[$(stamp)] existing training/evaluation process; refusing to contend for GPUs" >&2
  pgrep -af '[m]ain_ppo|[s]ft_trainer|[m]easure_pass_rate.py|[e]val_reasoning_suite.py' >&2 || true
  exit 2
fi

for model in "${MODEL_PATHS[@]}"; do
  if ! ls "$model"/*.safetensors >/dev/null 2>&1; then
    echo "missing model weights: $model" >&2
    exit 2
  fi
done

# Freeze the exact ID/hash manifests before touching GPUs.
for dataset in "${DATASETS[@]}"; do
  "$PY" "$ROOT/scripts/eval_reasoning_suite.py" \
    --model none --model-name manifest --dataset "$dataset" --out /dev/null \
    --manifest "$MANIFESTS/$dataset.json" --data-only \
    > "$OUT/logs/manifest_${dataset}.log" 2>&1 || {
      echo "manifest failed: $dataset" >&2
      exit 2
    }
done

cat > "$OUT/run_config.json" <<EOF
{
  "started_at": "$(date --iso-8601=seconds)",
  "safe_deadline": "$SAFE_DEADLINE",
  "hard_deadline": "$HARD_DEADLINE",
  "start_cutoff": "$START_CUTOFF",
  "models": ["SFT-20k", "GRPO-100", "PPO-100", "DAPO-100"],
  "temperature": 1.0,
  "top_p": 1.0,
  "enable_thinking": true,
  "seed": 0,
  "layout": "two independent row shards per model; one GPU per shard"
}
EOF

# Preload all four model files into the host page cache once. /data1 is NAS.
for model in "${MODEL_PATHS[@]}"; do
  cat "$model"/*.safetensors >/dev/null
done

eval_one() {
  local gpu=$1 model_name=$2 model_path=$3 shard=$4 dataset=$5
  local now remain out log
  now=$(date +%s)
  remain=$(( $(epoch "$HARD_DEADLINE") - now ))
  if (( remain <= 0 )); then
    echo "[$(stamp)] hard deadline reached; skip $model_name/$dataset/$shard"
    return 0
  fi
  if [[ $dataset == olympiadbench ]] && (( now >= $(epoch "$START_CUTOFF") )); then
    echo "[$(stamp)] start cutoff reached; leave $model_name/$dataset partial"
    return 0
  fi
  mkdir -p "$RAW/$dataset"
  out="$RAW/$dataset/${model_name}__s${shard//\//of}.jsonl"
  log="$OUT/logs/${model_name}_${dataset}_s${shard//\//of}.log"
  echo "[$(stamp)] START gpu=$gpu model=$model_name dataset=$dataset shard=$shard"
  if timeout --signal=TERM --kill-after=60 "$remain" \
      env CUDA_VISIBLE_DEVICES="$gpu" \
      "$PY" "$ROOT/scripts/eval_reasoning_suite.py" \
        --model "$model_path" --model-name "$model_name" --dataset "$dataset" \
        --out "$out" --manifest "$MANIFESTS/$dataset.json" \
        --shard "$shard" --gpu-mem "$GPU_MEM" --enable-thinking --resume \
        --deadline "$SAFE_DEADLINE" \
        > "$log" 2>&1; then
    echo "[$(stamp)] DONE gpu=$gpu model=$model_name dataset=$dataset shard=$shard"
  else
    local rc=$?
    echo "[$(stamp)] PARTIAL/FAIL rc=$rc gpu=$gpu model=$model_name dataset=$dataset shard=$shard" >&2
    return 1
  fi
}

run_worker() {
  local gpu=$1 model_name=$2 model_path=$3 shard=$4 failed=0 dataset
  for dataset in "${DATASETS[@]}"; do
    eval_one "$gpu" "$model_name" "$model_path" "$shard" "$dataset" || failed=1
  done
  return "$failed"
}

run_sft_math500() {
  local pids=() failed=0 shard
  echo "[$(stamp)] START SFT-20k MATH500 n=8 with four shards"
  for shard in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((shard + 4)) \
      "$PY" "$ROOT/scripts/measure_pass_rate.py" \
        --model "${MODEL_PATHS[0]}" --n 8 --limit 500 --max-tokens 16384 \
        --temperature 1.0 --top-p 1.0 --tp 1 --gpu-mem "$GPU_MEM" \
        --enable-thinking --buckets math500 --shard "$shard/4" \
        --out "$RAW/math500/SFT-20k__s${shard}of4.json" \
        > "$OUT/logs/SFT-20k_math500_s${shard}of4.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  if (( failed == 0 )); then
    "$PY" "$ROOT/scripts/merge_eval_shards.py" \
      --input-glob "$RAW/math500/SFT-20k__s*of4.json" \
      --model SFT-20k --output "$RAW/math500/SFT-20k_merged.json" \
      > "$OUT/logs/SFT-20k_math500_merge.log" 2>&1 || failed=1
  fi
  echo "[$(stamp)] END SFT-20k MATH500 failed=$failed"
  return "$failed"
}

# First half of every benchmark starts immediately on GPUs 0-3.
primary_pids=()
for i in 0 1 2 3; do
  run_worker "$i" "${MODELS[$i]}" "${MODEL_PATHS[$i]}" 0/2 \
    > "$OUT/logs/worker_${MODELS[$i]}_s0of2.driver.log" 2>&1 &
  primary_pids+=("$!")
done

# GPUs 4-7 first fill the missing SFT MATH500 baseline, then process the second
# half of each model's suite. This uses every GPU without rerunning RL MATH500.
run_sft_math500 || true
secondary_pids=()
for i in 0 1 2 3; do
  run_worker "$((i + 4))" "${MODELS[$i]}" "${MODEL_PATHS[$i]}" 1/2 \
    > "$OUT/logs/worker_${MODELS[$i]}_s1of2.driver.log" 2>&1 &
  secondary_pids+=("$!")
done

worker_fail=0
for pid in "${primary_pids[@]}" "${secondary_pids[@]}"; do
  wait "$pid" || worker_fail=1
done

"$PY" "$ROOT/scripts/merge_reasoning_suite.py" \
  --input-dir "$RAW" --manifest-dir "$MANIFESTS" --output-dir "$SUMMARY" \
  --project-root "$ROOT" --allow-partial \
  > "$OUT/logs/merge_reasoning_suite.log" 2>&1 || worker_fail=1

echo "[$(stamp)] ALL WORKERS FINISHED worker_fail=$worker_fail"
echo "summary: $SUMMARY/summary.md"
exit "$worker_fail"
