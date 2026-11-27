#!/usr/bin/env bash
# R3 — PPO 对照：与 R2 GRPO 使用同一 SFT 起点、L1-L4 课程池和 rollout 配置。
# 用法：STEPS=2 bash scripts/r3_ppo_curriculum.sh（先做短测试）
set -xeuo pipefail

ROOT=${PROJECT_DIR}
cd "$ROOT/verl-v080"
source "$ROOT/scripts/_common_env.sh"

MODEL=${CKPT_DIR}/s1_sft_20k_v2/global_step_624/huggingface
DATA=${DATA_DIR}
TRAIN="$DATA/math_curriculum/train_L1_L4_balanced.parquet"
VAL="$DATA/math500/test.parquet"
STEPS=${STEPS:-100}
TEST_FREQ=${TEST_FREQ:-10}
SAVE_FREQ=${SAVE_FREQ:-50}
EXP=${EXP:-r3_ppo_curriculum_sft20k_n8_16k}
CRITIC_WARMUP=${CRITIC_WARMUP:-5}
CKPT=${CKPT_DIR}/$EXP
LOGDIR="$ROOT/results/ppo"
mkdir -p "$CKPT" "$LOGDIR"

warm_cache "$MODEL"

"$PY" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    algorithm.gamma=1.0 \
    algorithm.lam=1.0 \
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
    critic.model.path="$MODEL" \
    critic.model.use_remove_padding=True \
    critic.model.enable_gradient_checkpointing=True \
    critic.optim.lr=1e-5 \
    critic.use_dynamic_bsz=True \
    critic.ppo_max_token_len_per_gpu=32768 \
    critic.fsdp.param_offload=False \
    critic.fsdp.optimizer_offload=False \
    trainer.critic_warmup="$CRITIC_WARMUP" \
    trainer.logger="$LOGGER" \
    trainer.project_name=verl_rl_posttrain \
    trainer.experiment_name="$EXP" \
    trainer.n_gpus_per_node=8 trainer.nnodes=1 \
    trainer.total_training_steps="$STEPS" trainer.total_epochs=99 \
    trainer.test_freq="$TEST_FREQ" trainer.save_freq="$SAVE_FREQ" \
    trainer.default_local_dir="$CKPT" \
    "$@"
