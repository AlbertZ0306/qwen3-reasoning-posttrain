#!/usr/bin/env bash
# ============================================================================
# 通宵流水线：Base → SFT(三档) → 验证 → RL 探针 → RL 主跑
#
#   硬截止 2026-08-26 09:00。每阶段启动前检查剩余时间，并用 timeout 兜底，
#   保证绝不越线。最后的 RL 主跑按剩余时间自动折算步数。
#
#   用法：
#     bash scripts/run_overnight_pipeline.sh              # 正常跑
#     DEADLINE="2026-08-26 07:30" bash ...                # 自定义截止
#     DRYRUN=1 bash ...                                   # 只打印计划不执行
#
#   断点续跑：已完成的阶段会被自动跳过（按产物存在与否判断），
#   中途挂掉后直接重新执行本脚本即可。
#
#   依据：docs/BASE_SFT_ROADMAP.md、docs/EXPERIMENT_LOG.md（C0-C4 标定结论）
# ============================================================================
set -uo pipefail

ROOT=${PROJECT_DIR}
cd "$ROOT/verl-v080"
source "$ROOT/scripts/_common_env.sh"

DEADLINE=${DEADLINE:-"2026-08-26 09:00:00"}
RESERVE=${RESERVE:-600}          # 收尾预留 10 分钟
DRYRUN=${DRYRUN:-0}

DEADLINE_TS=$(date -d "$DEADLINE" +%s) || { echo "截止时间格式错误: $DEADLINE"; exit 1; }
BASE=${MODEL_DIR}/Qwen3-1.7B-Base
SFTDATA=${DATA_DIR}/sft_coldstart
DATA=${DATA_DIR}
CKPTROOT=${CKPT_DIR}             # 统一存放在 /data1；项目不再向 /data2 写数据
LOGDIR="$ROOT/results/overnight"
mkdir -p "$LOGDIR" "$CKPTROOT"

# ---------------------------------------------------------------- 工具函数
ts()      { date '+%m-%d %H:%M:%S'; }
remain()  { echo $(( DEADLINE_TS - $(date +%s) - RESERVE )); }
hhmm()    { printf '%dh%02dm' $(( $1 / 3600 )) $(( ($1 % 3600) / 60 )); }

banner() { echo; echo "════════════════════════════════════════════════════════════"; \
           echo "[$(ts)] $*   (剩余 $(hhmm "$(remain)"))"; \
           echo "════════════════════════════════════════════════════════════"; }

# 清理孤儿：父进程被杀后 vLLM EngineCore / torchrun worker 会继续占满显存
cleanup_gpu() {
  pkill -f "[m]ain_ppo"        2>/dev/null
  pkill -f "[s]ft_trainer"     2>/dev/null
  sleep 5
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    kill -9 "$p" 2>/dev/null
  done
  sleep 10
}

# run_stage <名称> <最少需要秒数> <日志文件> <命令...>
#   时间不够 -> 跳过；否则用 timeout(剩余时间) 执行，绝不越过截止
run_stage() {
  local name=$1 need=$2 log=$3; shift 3
  local left; left=$(remain)
  banner "$name"
  if [ "$left" -lt "$need" ]; then
    echo "  ⏭  跳过：剩余 $(hhmm "$left") < 需要 $(hhmm "$need")"
    SKIPPED+=("$name"); return 2
  fi
  if [ "$DRYRUN" = "1" ]; then echo "  [DRYRUN] $*"; return 0; fi
  cleanup_gpu
  local t0=$SECONDS
  timeout "$left" "$@" > "$log" 2>&1
  local rc=$?
  local dur=$(( SECONDS - t0 ))
  if   [ $rc -eq 124 ]; then echo "  ⏰ 触发截止时间被中止（已跑 $(hhmm $dur)）"; TIMEDOUT+=("$name")
  elif [ $rc -ne 0 ];   then echo "  ❌ 退出码 $rc（已跑 $(hhmm $dur)）"; tail -25 "$log"; FAILED+=("$name")
  else                       echo "  ✅ 完成，用时 $(hhmm $dur)"; DONE+=("$name"); fi
  return $rc
}

SKIPPED=(); FAILED=(); DONE=(); TIMEDOUT=()

# 找 SFT 产物里最新的 global_step_* 目录
latest_step() { ls -d "$1"/global_step_* 2>/dev/null | sort -V | tail -1; }

# ================================================================ 阶段 1：SFT
# 依据 BASE_SFT_ROADMAP §3：lr=1e-5（比 RL 的 1e-6 大一个量级，SFT 惯例）
# max_length=6144：20k 档实测 max=5419（1 条），5120 会在 truncation=error 下崩
sft_arm() {
  local arm=$1
  local exp="s1_sft_${arm}"
  "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node=8 \
      -m verl.trainer.sft_trainer \
      data.train_files="$SFTDATA/train_${arm}.parquet" \
      data.messages_key=messages \
      data.custom_cls.path="$ROOT/scripts/sft_dataset_singleturn.py" \
      data.custom_cls.name=SingleTurnThinkSFTDataset \
      data.train_batch_size=64 \
      data.micro_batch_size_per_gpu=2 \
      data.max_length=6144 \
      data.truncation=error \
      data.use_dynamic_bsz=True \
      data.max_token_len_per_gpu=16384 \
      engine=fsdp \
      model.path="$BASE" \
      model.use_remove_padding=true \
      optim.lr=1e-5 \
      checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
      trainer.default_local_dir="$CKPTROOT/$exp" \
      trainer.project_name=verl_rl_posttrain \
      trainer.experiment_name="$exp" \
      trainer.logger="$LOGGER" \
      trainer.total_epochs=2 \
      trainer.seed=1
}

# hf_model 没存成的话用 model_merger 兜底（RL 需要 HF 格式才能加载）
ensure_hf() {
  local dir; dir=$(latest_step "$CKPTROOT/s1_sft_$1")
  [ -z "$dir" ] && { echo "  ⚠ 未找到 $1 的 ckpt"; return 1; }
  if [ -f "$dir/huggingface/config.json" ] && ls "$dir/huggingface"/*.safetensors >/dev/null 2>&1; then
    echo "  HF 格式已就绪: $dir/huggingface"; return 0
  fi
  echo "  合并为 HF 格式 ..."
  "$PY" -m verl.model_merger merge --backend fsdp \
        --local_dir "$dir" --target_dir "$dir/huggingface" >> "$LOGDIR/merge_$1.log" 2>&1
}

for ARM in 1k 5k 20k; do
  D=$(latest_step "$CKPTROOT/s1_sft_$ARM")
  if [ -n "$D" ] && [ -f "$D/huggingface/config.json" ]; then
    banner "阶段1 SFT $ARM"; echo "  ⏭  已存在，跳过：$D"; DONE+=("SFT-$ARM(已有)"); continue
  fi
  case $ARM in 1k) NEED=1500;; 5k) NEED=2700;; 20k) NEED=6000;; esac
  run_stage "阶段1 SFT $ARM" $NEED "$LOGDIR/sft_$ARM.log" bash -c "$(declare -f sft_arm); \
      ROOT='$ROOT' BASE='$BASE' SFTDATA='$SFTDATA' CKPTROOT='$CKPTROOT' LOGGER='$LOGGER' PY='$PY'; sft_arm $ARM"
  [ $? -eq 0 ] && ensure_hf "$ARM"
done

# ============================================== 阶段 2：三档 ckpt 的 pass rate 验证
# 四项硬门槛（BASE_SFT_ROADMAP §3.3）：任何一档不达标就不该进 RL
#   截断率<5% / 格式损失<15% / pass@1 ∈ 20-60% / eff@16>40%
# ⚠ 必须 --enable-thinking：SFT 教会模型自己发 <think>，非思考口径测出来是错的
PR_OUT="$ROOT/results/pass_rate_sft"
mkdir -p "$PR_OUT"
for ARM in 1k 5k 20k; do
  D=$(latest_step "$CKPTROOT/s1_sft_$ARM"); M="$D/huggingface"
  [ -f "$M/config.json" ] || { echo "[$(ts)] 阶段2 $ARM：无 ckpt，跳过"; SKIPPED+=("验证-$ARM"); continue; }
  [ -f "$PR_OUT/sft_$ARM.json" ] && { echo "[$(ts)] 阶段2 $ARM：已有结果，跳过"; continue; }
  run_stage "阶段2 验证 SFT-$ARM" 900 "$LOGDIR/passrate_$ARM.log" \
      "$PY" "$ROOT/scripts/measure_pass_rate.py" \
      --model "$M" --n 16 --limit 120 --max-tokens 8192 \
      --tp 1 --gpu-mem 0.85 --enable-thinking \
      --buckets math_train,math500 --out "$PR_OUT/sft_$ARM.json"
done

# ================================================== 阶段 3：RL 可行性探针（5k 档）
# 这是整条路线的关键决策点（BASE_SFT_ROADMAP §4）：
#   pg_clipfrac > 1%  -> clip 家族有救，E4 恢复 GSPO/CISPO/GMPO 对照
#   仍 < 0.5%         -> E4 改为优势估计器对照（rloo/opo/otb/reinforce++）
# ⚠ enable_thinking=True：与 SFT 教出的格式一致（E1a 同源的坑）
rl_run() {   # rl_run <模型路径> <实验名> <步数>
  "$PY" -m verl.trainer.main_ppo \
      algorithm.adv_estimator=grpo \
      algorithm.use_kl_in_reward=False \
      data.train_files="$DATA/math/train_L5.parquet" \
      data.val_files="$DATA/math500/test.parquet" \
      data.train_batch_size=128 \
      data.max_prompt_length=1024 \
      data.max_response_length=8192 \
      data.filter_overlong_prompts=True \
      data.truncation=error \
      +data.apply_chat_template_kwargs.enable_thinking=True \
      actor_rollout_ref.model.path="$1" \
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
      actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
      actor_rollout_ref.rollout.n=16 \
      actor_rollout_ref.rollout.temperature=1.0 \
      actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
      actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576 \
      actor_rollout_ref.rollout.val_kwargs.n=4 \
      actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
      actor_rollout_ref.rollout.val_kwargs.do_sample=True \
      actor_rollout_ref.ref.fsdp_config.param_offload=True \
      actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
      actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24576 \
      trainer.critic_warmup=0 \
      trainer.logger="$LOGGER" \
      trainer.project_name=verl_rl_posttrain \
      trainer.experiment_name="$2" \
      trainer.n_gpus_per_node=8 trainer.nnodes=1 \
      trainer.total_training_steps="$3" trainer.total_epochs=99 \
      trainer.test_freq="$4" trainer.save_freq=-1 \
      trainer.default_local_dir="$CKPTROOT/$2"
}

PROBE_M=$(latest_step "$CKPTROOT/s1_sft_5k")/huggingface
if [ -f "$PROBE_M/config.json" ]; then
  run_stage "阶段3 RL 探针（5k，8 步）" 2400 "$LOGDIR/rl_probe_5k.log" \
      bash -c "$(declare -f rl_run); PY='$PY' DATA='$DATA' LOGGER='$LOGGER' CKPTROOT='$CKPTROOT'; \
               rl_run '$PROBE_M' 's3_probe_sft5k' 8 -1"
else
  banner "阶段3 RL 探针"; echo "  ⏭  5k ckpt 不可用，跳过"; SKIPPED+=("RL探针")
fi

# ============================================ 阶段 4：RL 主跑（用尽剩余时间）
# 按剩余时间折算步数。E1b 实测 250 s/步（含长度增长上漂），SFT 后是长 CoT，
# 保守按 320 s/步 估，并再留 12 分钟给启动+末次评测。
LEFT=$(remain)
STEPS=$(( (LEFT - 720) / 320 ))
[ "$STEPS" -gt 120 ] && STEPS=120
if [ "$STEPS" -ge 10 ] && [ -f "$PROBE_M/config.json" ]; then
  run_stage "阶段4 RL 主跑（5k 档，$STEPS 步）" 3600 "$LOGDIR/rl_main_5k.log" \
      bash -c "$(declare -f rl_run); PY='$PY' DATA='$DATA' LOGGER='$LOGGER' CKPTROOT='$CKPTROOT'; \
               rl_run '$PROBE_M' 's4_rl_sft5k' $STEPS 10"
else
  banner "阶段4 RL 主跑"; echo "  ⏭  剩余时间只够 $STEPS 步（<10），跳过"; SKIPPED+=("RL主跑")
fi

# ==================================================================== 收尾
banner "全部结束"
echo "完成 : ${DONE[*]:-无}"
echo "跳过 : ${SKIPPED[*]:-无}"
echo "超时 : ${TIMEDOUT[*]:-无}"
echo "失败 : ${FAILED[*]:-无}"
echo
echo "日志 : $LOGDIR/"
echo "ckpt : $CKPTROOT/"
echo "验证 : $PR_OUT/   （汇总: $PY $ROOT/scripts/merge_pass_rate.py $PR_OUT）"
echo
echo "早上要看的三件事："
echo "  1. 阶段2 四项门槛 —— 截断率<5% / 格式损失<15% / pass@1 20-60% / eff@16>40%"
echo "  2. 阶段3 的 actor/pg_clipfrac —— >1% 则 E4 可用 IS 家族，<0.5% 则改优势估计器对照"
echo "  3. 阶段4 的 val MATH-500 mean@4 曲线与 response_length/clip_ratio"
cleanup_gpu
