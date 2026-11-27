#!/usr/bin/env bash
# 并行测量 pass rate 矩阵：4 个模型 × 2 个数据分片 = 8 个 TP=1 进程，一进程一卡。
#
# 为什么不用 TP=2：本机是 PHB 拓扑（无 NVLink），TP 会让每层都跨 PCIe all-reduce。
# 模型只有 4-8GB，单卡 72GB 装得下，分片纯属自找通信开销。
# 同样两张卡，跑 2 个独立 TP=1 引擎各处理一半数据，零跨卡通信，更快。
#
# 前提：GPU 空闲。先 `nvidia-smi` 确认没有别的进程占显存。
set -uo pipefail

PY=${CONDA_DIR}/envs/verl/bin/python
SCRIPT=${PROJECT_DIR}/scripts/measure_pass_rate.py
M=${MODEL_DIR}
OUT=${PROJECT_DIR}/results/pass_rate
mkdir -p "$OUT"

export TORCH_CUDA_ARCH_LIST="12.0"

N=${N:-16}              # 对齐你打算用的 rollout.n
LIMIT=${LIMIT:-500}     # 每个数据集抽多少唯一题（有分档时按档均分）
MAXTOK=${MAXTOK:-3072}  # 给宽一点：截断会伪装成答错，污染有效率判断

# 两个分片的数据集划分，题量大致均衡
SHARD_A=${SHARD_A:-math_train,math500,aime24}
SHARD_B=${SHARD_B:-dapo17k,gsm8k_train,gsm8k_test}

declare -a MODELS=(
  Qwen3-4B-Base
  Qwen3-4B-Instruct-2507
  Qwen3-1.7B-Base
  Qwen3-1.7B
)

gpu=0
for model in "${MODELS[@]}"; do
  for shard in A B; do
    buckets=$([ "$shard" = A ] && echo "$SHARD_A" || echo "$SHARD_B")
    echo "[launch] GPU$gpu <- $model / shard$shard ($buckets)"
    CUDA_VISIBLE_DEVICES=$gpu nohup "$PY" "$SCRIPT" \
        --model "$M/$model" \
        --n "$N" --limit "$LIMIT" --max-tokens "$MAXTOK" \
        --tp 1 --gpu-mem 0.85 --buckets "$buckets" \
        --out "$OUT/${model}__${shard}.json" \
        > "$OUT/${model}__${shard}.log" 2>&1 &
    gpu=$((gpu + 1))
  done
done

echo "8 个进程已启动，等待完成..."
wait

echo
echo "==== 全部完成，汇总 ===="
"$PY" - <<'EOF'
import glob, json, os
rows = []
for f in sorted(glob.glob('${PROJECT_DIR}/results/pass_rate/*.json')):
    model = os.path.basename(f)[:-5].split('__')[0]
    for r in json.load(open(f)):
        r['model'] = model
        rows.append(r)
if not rows:
    raise SystemExit('无结果，检查 *.log')

effk = sorted((k for k in rows[0] if k.startswith('eff@')), key=lambda s: int(s[4:]))
rows.sort(key=lambda r: (r['model'], r['kind'], r['bucket'], str(r['level'])))

print(f"{'模型':<24}{'数据集':<13}{'用途':<7}{'难度':<11}{'pass@1':>9}{'全错':>7}"
      f"{'截断':>7}{'p50':>6}{'p95':>6}{'p99':>6}" + "".join(f"{k:>9}" for k in effk))
for r in rows:
    print(f"{r['model']:<24}{r['bucket']:<13}{r['kind']:<7}{str(r['level']):<11}"
          f"{r['pass@1']:>8.1%}{r['all_fail']:>7.1%}{r['trunc']:>7.1%}"
          f"{r['len_p50']:>6}{r['len_p95']:>6}{r['len_p99']:>6}"
          + "".join(f"{r[k]:>9.1%}" for k in effk))

p99 = max(r['len_p99'] for r in rows)
print(f"\n长度建议: 全局 p99 = {p99} -> max_response_length 取 "
      f"{((p99 * 3 // 2) + 511) // 512 * 512}（p99 × 1.5 向上取整到 512）")

bad = [r for r in rows if r['trunc'] > 0.05]
if bad:
    print(f"\n⚠ {len(bad)} 档截断率 >5%，pass@1/有效率被低估，调大 MAXTOK 重测：")
    for r in bad[:10]:
        print(f"    {r['model']} / {r['bucket']} / {r['level']}  截断={r['trunc']:.1%}")

train = [r for r in rows if r['kind'] == 'train']
if train:
    key = effk[-1]
    print(f"\n推荐训练池（按 {key} 排序，Top 12）:")
    for r in sorted(train, key=lambda r: -r[key])[:12]:
        print(f"    {r[key]:6.1%}  {r['model']:<24}{r['bucket']}/{r['level']}")
EOF
