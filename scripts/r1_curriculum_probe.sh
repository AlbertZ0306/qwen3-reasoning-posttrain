#!/usr/bin/env bash
# R1 — 20k v2 起点的 L1-L4 平衡课程 GRPO 探针。
# 只跑 8 步；每步/验证都监控分档 reward、长度与截断。通过后才能扩成长 run。
set -xeuo pipefail

ROOT=${PROJECT_DIR}
cd "$ROOT/verl-v080"
source "$ROOT/scripts/_common_env.sh"

MODEL=${CKPT_DIR}/s1_sft_20k_v2/global_step_624/huggingface
DATA=${DATA_DIR}
TRAIN="$DATA/math_curriculum/train_L1_L4_balanced.parquet"
VAL="$DATA/math500/test.parquet"
EXP=r1_curriculum_sft20k_l1l4_probe
CKPT=${CKPT_DIR}/$EXP

warm_cache "$MODEL"

"$PY" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$TRAIN" \
    data.val_files="$VAL" \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=16384 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    +data.apply_chat_template_kwargs.enable_thinking=True \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
    trainer.critic_warmup=0 \
    trainer.logger="$LOGGER" \
    trainer.project_name=verl_rl_posttrain \
    trainer.experiment_name="$EXP" \
    trainer.n_gpus_per_node=8 trainer.nnodes=1 \
    trainer.total_training_steps=8 trainer.total_epochs=99 \
    trainer.test_freq=4 trainer.save_freq=-1 \
    trainer.default_local_dir="$CKPT" \
    "$@"
