#!/usr/bin/env bash
# ppo_mini_batch_size sweep：32 / 16 / 8（train_batch_size 固定 128，比值 4 / 8 / 16）
#
# ── 实验目的 ────────────────────────────────────────────────────────────
# 定出 E2-E4 全线锁死的 off-policy 程度，使 E3/E4 的裁剪类算法可观测。
#
# 为什么必须做：E1 实测 pg_clipfrac 稳定在 0.09-0.12%、ppo_kl ~1e-5，
# 即 99.9% 的 token 重要性比值贴在 1 附近，clip 几乎从不触发。
# 而 E3 的 clip-higher（0.2→0.28）和 E4 的 GSPO/CISPO/GMPO 全都是在改
# 「比值如何裁剪」——比值恒为 1 时这些方法在数学上相互等价，
# 会得到几条重合曲线，误判成「这些方法没用」。
#
# 为什么不调 lr：DAPO / entropy-kl_cov / GSPO / CISPO 官方脚本全部 lr=1e-6，
# 是公认稳定值。真正区分各家的是 batch/mini 比值：
#   GRPO 原论文 μ=1（纯 on-policy） | verl 示例 2-8 | DAPO 16 | entropy 8
# DAPO 的比值 16 与 clip-higher 是配套的：先制造足够的比值偏移，放宽上界才有意义。
#
# ── 判据 ────────────────────────────────────────────────────────────────
# 选使 pg_clipfrac 落入 5-20% 的最小比值。落不进去则说明 1.7B 模型在 lr=1e-6
# 下天然低漂移，需要在 EXPERIMENT_PLAN 里重新论证 E4 的可行性。
#
# ── 控制 ────────────────────────────────────────────────────────────────
# train_batch_size 固定 128（2304 题整除，18 步/epoch，2048 序列/步）。
# 一经确定，全部 13 个 run 锁死同一组 (128, mini)，保证「同数据量、同更新次数、
# 只换算法」，任何差异才能归因到算法本身。
set -uo pipefail

cd ${PROJECT_DIR}/verl-v080
source ${PROJECT_DIR}/scripts/_common_env.sh

MODEL=${MODEL_DIR}/Qwen3-1.7B
DATA=${DATA_DIR}
OUT=${PROJECT_DIR}/results/sweep_minibatch
mkdir -p "$OUT"
warm_cache "$MODEL"

STEPS=${STEPS:-8}
GPU_MEM=${GPU_MEM:-0.5}   # 若 gpu_mem sweep 已给出更优值，用它覆盖

for MINI in 32 16 8; do
  EXP="sweep_mini_${MINI}"
  echo "=========== ppo_mini_batch_size=$MINI (比值 $((128/MINI))) ==========="
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  sleep 10

  "$PY" -m verl.trainer.main_ppo \
      algorithm.adv_estimator=grpo \
      algorithm.use_kl_in_reward=False \
      data.train_files="$DATA/math/train_L5.parquet" \
      data.val_files="$DATA/math500/test.parquet" \
      data.train_batch_size=128 \
      data.max_prompt_length=1024 \
      data.max_response_length=6144 \
      data.filter_overlong_prompts=True \
      data.truncation=error \
      +data.apply_chat_template_kwargs.enable_thinking=False \
      actor_rollout_ref.model.path="$MODEL" \
      actor_rollout_ref.model.use_remove_padding=True \
      actor_rollout_ref.model.enable_gradient_checkpointing=True \
      actor_rollout_ref.actor.strategy=fsdp2 \
      actor_rollout_ref.actor.optim.lr=1e-6 \
      actor_rollout_ref.actor.ppo_mini_batch_size="$MINI" \
      actor_rollout_ref.actor.use_dynamic_bsz=True \
      actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 \
      actor_rollout_ref.actor.use_kl_loss=True \
      actor_rollout_ref.actor.kl_loss_coef=0.001 \
      actor_rollout_ref.actor.kl_loss_type=low_var_kl \
      actor_rollout_ref.actor.entropy_coeff=0 \
      actor_rollout_ref.actor.fsdp_config.param_offload=False \
      actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
      actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEM" \
      actor_rollout_ref.rollout.n=16 \
      actor_rollout_ref.rollout.temperature=1.0 \
      actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
      actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576 \
      actor_rollout_ref.ref.fsdp_config.param_offload=True \
      actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
      actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24576 \
      trainer.logger='["console","tensorboard"]' \
      trainer.project_name=verl_rl_posttrain \
      trainer.experiment_name="$EXP" \
      trainer.n_gpus_per_node=8 \
      trainer.nnodes=1 \
      trainer.total_training_steps="$STEPS" \
      trainer.total_epochs=1 \
      trainer.test_freq=-1 \
      trainer.save_freq=-1 \
      > "$OUT/${EXP}.log" 2>&1 || echo "  -> 退出码 $?"
done

echo; echo "==== 汇总 ===="
"$PY" ${PROJECT_DIR}/scripts/sweep_minibatch_report.py
