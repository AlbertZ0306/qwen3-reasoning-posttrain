#!/usr/bin/env bash
# E1 冒烟：Qwen3-1.7B + MATH train L5 + GRPO
#
# 目的是打通 rollout -> reward -> advantage -> update 全链路并拿到 timing 基线，
# 不追求效果。所有选型都有 pass rate 实测支撑，见 docs/PASS_RATE_METHODOLOGY.md §6.3：
#
#   模型/数据  Qwen3-1.7B + MATH train L5（2304 题）
#             pass@1 46.0% / eff@16 66.7% / 格式损失 0.4% / 截断 0.4%
#             —— 不用 GSM8K：strict `####` 口径下格式损失 73.8%，reward 打不出来
#   评测      MATH500（500 题，按难度分档看；L5 起点 44.5%，头顶 55% 空间）
#   响应长度  6144 —— 由 L5 实测长度分布定：截断率 4096→4.9%，6144→0.8%，
#             再加到 8192 无收益。p50=1197 p95=4064 p99=5492
#   rollout.n 16 —— eff@16 66.7% vs eff@4 41.1%，n=4 会浪费四成可用 prompt
#
# 硬件适配（8×72GB Blackwell，PHB 无 NVLink，见 RL_POSTTRAIN_PLAN.md §1.3）：
#   TP=1（零跨卡通信）/ FSDP2 / dynamic bsz 摊薄 all-gather / 不 offload
set -xeuo pipefail

cd ${PROJECT_DIR}/verl-v080

source ${PROJECT_DIR}/scripts/_common_env.sh

MODEL=${MODEL:-${MODEL_DIR}/Qwen3-1.7B}
DATA=${DATA_DIR}
EXP=${EXP:-e1_smoke_qwen3_1.7b_mathL5_grpo_nothink}
CKPT=${CKPT:-${CKPT_DIR}/$EXP}
mkdir -p "$(dirname "$CKPT")"

warm_cache "$MODEL"

"$PY" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    \
    data.train_files="$DATA/math/train_L5.parquet" \
    data.val_files="$DATA/math500/test.parquet" \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=6144 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    \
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
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576 \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24576 \
    \
    trainer.critic_warmup=0 \
    trainer.logger="$LOGGER" \
    trainer.project_name=verl_rl_posttrain \
    trainer.experiment_name="$EXP" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.total_training_steps=20 \
    trainer.total_epochs=2 \
    trainer.test_freq=5 \
    trainer.save_freq=-1 \
    trainer.default_local_dir="$CKPT" \
    "$@"
