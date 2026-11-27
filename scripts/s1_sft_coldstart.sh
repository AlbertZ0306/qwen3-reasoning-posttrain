#!/usr/bin/env bash
# S1 v2 — 冷启动 SFT：Qwen3-1.7B-Base + OpenR1-Math-220k，三档 1k / 5k / 20k
#
# 依据 docs/BASE_SFT_ROADMAP.md：
#   数据  scripts/prepare_sft_data.py 产出，保留 <think>，assistant token ≤4096，
#         correctness_count≥1（Math-Verify 校验过），嵌套抽样 1k ⊂ 5k ⊂ 20k，seed=1
#   实测  p50=2574  p95=3926  max=4096  （prompt p99 仅 324）
#
# 关于 enable_thinking：已验证 apply_chat_template 在**带 assistant 内容**时，
# True/False 渲染完全一致（think 标签原样保留），故 SFT 阶段无需设置。
# 冲突只在 RL 采样时（add_generation_prompt=True）：那时必须用 True，
# 否则模板注入空的 <think></think>，与 SFT 教出的格式打架。—— E1a 同源的坑。
set -xeuo pipefail

cd ${PROJECT_DIR}/verl-v080
source ${PROJECT_DIR}/scripts/_common_env.sh

MODEL=${MODEL:-${MODEL_DIR}/Qwen3-1.7B-Base}
DATA=${DATA_DIR}/sft_coldstart
OUT=${PROJECT_DIR}/results/sft
CKPTROOT=${CKPT_DIR}
mkdir -p "$OUT" "$CKPTROOT"
warm_cache "$MODEL"

LR=${LR:-1e-5}                 # SFT 惯例，比 RL 的 1e-6 大一个量级
EPOCHS=${EPOCHS:-2}
MAXLEN=${MAXLEN:-6144}         # 完整模板实测 max=5419；truncation=error 下需覆盖 prompt+assistant+模板
MBS=${MBS:-2}                  # micro batch per gpu；配 use_dynamic_bsz 后主要看 token 上限
GBS=${GBS:-64}                 # global batch size（样本数）

for ARM in 1k 5k 20k; do
  EXP="s1_sft_${ARM}_v2"
  CKPT="${CKPTROOT}/${EXP}"
  echo "=========== SFT ${ARM} ==========="
  # 清理上一轮可能残留的孤儿进程（vLLM/torchrun 都可能留）
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  sleep 8

  "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node=8 \
      -m verl.trainer.sft_trainer \
      data.train_files="${DATA}/train_${ARM}.parquet" \
      data.messages_key=messages \
      data.custom_cls.path=${PROJECT_DIR}/scripts/sft_dataset_singleturn.py \
      data.custom_cls.name=SingleTurnThinkSFTDataset \
      data.train_batch_size="${GBS}" \
      data.micro_batch_size_per_gpu="${MBS}" \
      data.max_length="${MAXLEN}" \
      data.truncation=error \
      data.use_dynamic_bsz=True \
      data.max_token_len_per_gpu=16384 \
      engine=fsdp \
      model.path="${MODEL}" \
      model.use_remove_padding=true \
      optim.lr="${LR}" \
      checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
      trainer.default_local_dir="${CKPT}" \
      trainer.project_name=verl_rl_posttrain \
      trainer.experiment_name="${EXP}" \
      trainer.logger="${LOGGER}" \
      trainer.total_epochs="${EPOCHS}" \
      trainer.seed=1 \
      > "${OUT}/${EXP}.log" 2>&1

  echo "  ${ARM} 完成，ckpt: ${CKPT}"
  ls "${CKPT}" 2>/dev/null | head -5
done

echo "==== S1 三档 SFT 全部结束 ===="
