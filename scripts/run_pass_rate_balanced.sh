#!/usr/bin/env bash
# 按实测吞吐分配 GPU 的 pass rate 测量。
#
# 上一版按 bucket 分片，负载严重不均：1.7B 半小时跑完，4 张卡空转 2 小时等 4B-Base。
# 这一版改成：
#   1) 按各模型实测吞吐（seq/min）分配卡数，慢的模型多给卡
#   2) 每个模型内部做「行级分片」，同组各卡工作量天然均衡
#   3) 快的两个 1.7B 模型在同两张卡上串行跑，把尾部空窗填上
#
# 实测吞吐（seq/min，n=16, max_tokens=12288）:
#   Qwen3-1.7B          ~250    -> 单卡约  66 min
#   Qwen3-1.7B-Base     ~130    -> 单卡约 127 min
#   Qwen3-4B-Instruct   ~50     -> 单卡约 329 min
#   Qwen3-4B-Base       ~40     -> 单卡约 411 min
#   合计 ~933 GPU-min，8 卡理论下限 117 min
#
# 分配 3/3/2 -> 预计 makespan ≈ 137 min
set -uo pipefail

PY=${CONDA_DIR}/envs/verl/bin/python
SCRIPT=${PROJECT_DIR}/scripts/measure_pass_rate.py
M=${MODEL_DIR}
OUT=${PROJECT_DIR}/results/pass_rate
mkdir -p "$OUT"
export TORCH_CUDA_ARCH_LIST="12.0"

N=${N:-16}
LIMIT=${LIMIT:-200}
MAXTOK=${MAXTOK:-12288}
ALL=math_train,dapo17k,gsm8k_train,math500,aime24,gsm8k_test

run() {  # run <gpu> <model> <shard_i> <shard_n>
  local gpu=$1 model=$2 i=$3 n=$4
  local tag="${model}__s${i}of${n}"
  echo "[GPU$gpu] $model  shard $i/$n"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$SCRIPT" \
      --model "$M/$model" --n "$N" --limit "$LIMIT" --max-tokens "$MAXTOK" \
      --tp 1 --gpu-mem 0.85 --buckets "$ALL" --shard "$i/$n" \
      --out "$OUT/${tag}.json" > "$OUT/${tag}.log" 2>&1
}

# GPU 0-2: Qwen3-4B-Base（最慢，3 卡）
for i in 0 1 2; do run $i Qwen3-4B-Base $i 3 & done
# GPU 3-5: Qwen3-4B-Instruct-2507（次慢，3 卡）
for i in 0 1 2; do run $((i+3)) Qwen3-4B-Instruct-2507 $i 3 & done
# GPU 6-7: 两个 1.7B 串行跑，先 Base（慢）后 Instruct（快）
for i in 0 1; do
  ( run $((i+6)) Qwen3-1.7B-Base $i 2; run $((i+6)) Qwen3-1.7B $i 2 ) &
done

wait
echo "==== 全部完成 ===="
"$PY" ${PROJECT_DIR}/scripts/merge_pass_rate.py
