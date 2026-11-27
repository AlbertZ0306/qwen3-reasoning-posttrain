#!/usr/bin/env bash
# R4 — DAPO 风格短测试：去 KL + clip-higher + 动态过滤 + token-mean。
# 与 R2 GRPO 相同起点/课程池，默认只跑 2 步；通过 STEPS 可扩展。
set -xeuo pipefail

ROOT=${PROJECT_DIR}
cd "$ROOT/verl-v080"
source "$ROOT/scripts/_common_env.sh"

MODEL=${CKPT_DIR}/s1_sft_20k_v2/global_step_624/huggingface
DATA=${DATA_DIR}
TRAIN="$DATA/math_curriculum/train_L1_L4_balanced.parquet"
VAL="$DATA/math500/test.parquet"
STEPS=${STEPS:-2}
TEST_FREQ=${TEST_FREQ:--1}
SAVE_FREQ=${SAVE_FREQ:--1}
EXP=${EXP:-r4_dapo_curriculum_sft20k_n8_16k_smoke}
CKPT=${CKPT_DIR}/$EXP
LOGDIR="$ROOT/results/dapo"
mkdir -p "$CKPT" "$LOGDIR"

warm_cache "$MODEL"

"$PY" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    +algorithm.filter_groups.enable=True \
    +algorithm.filter_groups.metric=acc \
    +algorithm.filter_groups.max_num_gen_batches=10 \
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
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=3.0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.use_kl_loss=False \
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
    trainer.total_training_steps="$STEPS" trainer.total_epochs=99 \
    trainer.test_freq="$TEST_FREQ" trainer.save_freq="$SAVE_FREQ" \
    trainer.default_local_dir="$CKPT" \
    "$@"
