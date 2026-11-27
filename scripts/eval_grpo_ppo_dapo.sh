#!/usr/bin/env bash
# Unified offline evaluation for GRPO/PPO/DAPO step-100 actors.
# Protocol: full MATH500, n=8, temperature=1.0, top_p=1.0, max_tokens=16384,
# thinking=True, seed=0, eight independent TP=1 row shards per model.
set -euo pipefail

ROOT=${PROJECT_DIR}
PY=${CONDA_DIR}/envs/verl/bin/python
OUT=${OUT:-$ROOT/results/offline_eval_step100}
N=${N:-8}
LIMIT=${LIMIT:-500}
MAXTOK=${MAXTOK:-16384}
SHARDS=${SHARDS:-8}
GPU_MEM=${GPU_MEM:-0.85}
mkdir -p "$OUT"

if pgrep -f '[m]ain_ppo|[s]ft_trainer|[m]easure_pass_rate.py' >/dev/null; then
  echo "已有训练或评测进程，拒绝争抢 GPU" >&2
  pgrep -af '[m]ain_ppo|[s]ft_trainer|[m]easure_pass_rate.py' >&2 || true
  exit 2
fi

run_eval() {
  local name=$1 run_dir=$2
  local actor="${CKPT_DIR}/$run_dir/global_step_100/actor"
  local model="$actor/hf_eval"
  local logdir="$OUT/$name"
  mkdir -p "$logdir"

  if ! ls "$model"/*.safetensors >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] merge $name actor -> $model"
    "$PY" -m verl.model_merger merge \
      --backend fsdp \
      --local_dir "$actor" \
      --target_dir "$model" \
      > "$logdir/merge.log" 2>&1
  fi

  echo "[$(date '+%F %T')] evaluate $name"
  local pids=()
  for shard in $(seq 0 $((SHARDS - 1))); do
    CUDA_VISIBLE_DEVICES=$shard TORCH_CUDA_ARCH_LIST=12.0 PYTHONUNBUFFERED=1 \
      "$PY" "$ROOT/scripts/measure_pass_rate.py" \
      --model "$model" \
      --n "$N" --limit "$LIMIT" --max-tokens "$MAXTOK" \
      --temperature 1.0 --top-p 1.0 --tp 1 --gpu-mem "$GPU_MEM" \
      --enable-thinking --buckets math500 --shard "$shard/$SHARDS" \
      --out "$logdir/${name}__s${shard}of${SHARDS}.json" \
      > "$logdir/${name}__s${shard}of${SHARDS}.log" 2>&1 &
    pids+=("$!")
  done

  local failed=0
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  if (( failed )); then
    echo "$name 至少一个分片失败，检查 $logdir/*.log" >&2
    return 1
  fi

  "$PY" "$ROOT/scripts/merge_eval_shards.py" \
    --input-glob "$logdir/${name}__s*of${SHARDS}.json" \
    --model "$name" \
    --output "$logdir/${name}_merged.json" \
    | tee "$logdir/summary.txt"
  echo "[$(date '+%F %T')] complete $name"
}

run_eval GRPO r2_grpo_curriculum_sft20k_n8_16k_until10
run_eval PPO  r3_ppo_curriculum_sft20k_n8_16k_100
run_eval DAPO r4_dapo_curriculum_sft20k_n8_16k_100

"$PY" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for name in ("GRPO", "PPO", "DAPO"):
    rows.extend(json.loads((out / name / f"{name}_merged.json").read_text()))
(out / "all_algorithms_merged.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
print(f"Combined results: {out / 'all_algorithms_merged.json'}")
PY

echo "全部完成：$OUT"
