#!/usr/bin/env bash
# gpu_memory_utilization A/B/C/D：0.5 / 0.7 / 0.8 / 0.9
#
# 背景：verl hybrid engine 把 FSDP 训练和 vLLM rollout 放在同一批 GPU 上，
# gpu_memory_utilization 只管 vLLM 那一半。开了 free_cache_engine + sleep 后
# 两个阶段的峰值不叠加，所以 0.5 偏保守——E1 实测训练峰值 40GB / 72GB，
# 有 32GB 长期闲置。生成占 49% 的步耗时，KV cache 越大并发越高。
#
# 测什么：timing_s/gen（唯一受影响的量）。顺带看会不会 OOM。
#
# 为什么必须串行跑满 8 卡：FSDP 按 GPU 数分片参数，卡数变了单卡显存占用也变，
# 少卡并行会改变被测量本身。
#
# 为什么关验证：test_freq=-1，避免 validation 混进 timing_s/step。
set -uo pipefail

cd ${PROJECT_DIR}/verl-v080
source ${PROJECT_DIR}/scripts/_common_env.sh

MODEL=${MODEL_DIR}/Qwen3-1.7B
DATA=${DATA_DIR}
OUT=${PROJECT_DIR}/results/sweep_gpumem
mkdir -p "$OUT"
warm_cache "$MODEL"

STEPS=${STEPS:-6}        # 第 1 步含 warmup，统计时丢弃

for UTIL in 0.5 0.7 0.8 0.9; do
  EXP="sweep_gpumem_${UTIL}"
  echo "=========== gpu_memory_utilization=$UTIL ==========="
  # 清理上一轮可能残留的 vLLM EngineCore 孤儿进程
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
      actor_rollout_ref.actor.ppo_mini_batch_size=32 \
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
      actor_rollout_ref.rollout.gpu_memory_utilization="$UTIL" \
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
      > "$OUT/${EXP}.log" 2>&1

  rc=$?
  if [ $rc -ne 0 ]; then
    echo "  -> 退出码 $rc"
    grep -oE "out of memory|OutOfMemoryError|No available memory for the cache blocks|Free memory on device[^.]*" \
        "$OUT/${EXP}.log" | sort -u | head -3 || true
  fi
done

echo; echo "==== 汇总 ===="
"$PY" ${PROJECT_DIR}/scripts/sweep_gpu_mem_report.py
