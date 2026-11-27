#!/usr/bin/env bash
# 所有实验脚本共用的环境配置。用法：source 本文件。
#
# 注意：nohup bash script.sh 不继承交互 shell 的 conda 环境，
# 所以必须用绝对路径的 python，不能依赖 `python3` 在 PATH 里的解析
# （踩过一次：解析到系统 python，报 ModuleNotFoundError: numpy）。

# ---------- 路径（公开版：原服务器绝对路径已替换为变量，按自己的环境覆盖） ----------
export WORK_DIR="${WORK_DIR:-$HOME/work}"
export PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export DATA_DIR="${DATA_DIR:-$WORK_DIR/data}"
export MODEL_DIR="${MODEL_DIR:-$WORK_DIR/models}"
export CKPT_DIR="${CKPT_DIR:-$WORK_DIR/rl_ckpt}"
export CONDA_DIR="${CONDA_DIR:-$HOME/miniconda3}"
export CACHE_DIR="${CACHE_DIR:-$WORK_DIR/.cache}"

PY=${CONDA_DIR}/envs/verl/bin/python
export PY

# 同一个坑的第二次：裸 `torchrun` 解析到 /usr/local/bin/torchrun（系统 py3.12），
# 报 ModuleNotFoundError: tensordict。把 conda env 的 bin 前置到 PATH 一次性根治，
# 顺带 TORCHRUN 变量给显式引用用。
export PATH="$(dirname "$PY"):$PATH"
TORCHRUN="$(dirname "$PY")/torchrun"
export TORCHRUN

# sm_120 (Blackwell RTX PRO)。不设的话 torch 会为所有可见架构编译，浪费启动时间
export TORCH_CUDA_ARCH_LIST="12.0"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export HYDRA_FULL_ERROR=1

# ---------- wandb ----------
# 登录：wandb login  （API key: https://wandb.ai/authorize）
# 未登录时自动降级为 offline，训练不会被卡住；事后 wandb sync 补传。
export WANDB_PROJECT="${WANDB_PROJECT:-verl_rl_posttrain}"
export WANDB_DIR="${WANDB_DIR:-${PROJECT_DIR}/results/wandb}"
mkdir -p "$WANDB_DIR"

if [ -z "${WANDB_MODE:-}" ]; then
  if [ -n "${WANDB_API_KEY:-}" ] || grep -qs "api.wandb.ai" ~/.netrc; then
    export WANDB_MODE=online
  else
    export WANDB_MODE=offline
    echo "[warn] 未检测到 wandb 凭证，本次以 offline 模式记录到 $WANDB_DIR" >&2
    echo "[warn] 事后补传：wandb sync $WANDB_DIR/offline-run-*" >&2
  fi
fi

# api.wandb.ai 实测 RTT 1.7s，调大超时避免上报拖慢训练主循环
export WANDB_HTTP_TIMEOUT="${WANDB_HTTP_TIMEOUT:-60}"
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-120}"
export WANDB_START_METHOD=thread

LOGGER="${LOGGER:-[\"console\",\"tensorboard\",\"wandb\"]}"
export LOGGER

# 预热页缓存：/data1 是 NAS，冷读 46 MB/s；命中页缓存 11 GB/s。
# 8 个 worker 各加载一次模型，冷读要 8×65s。
warm_cache() { cat "$1"/*.safetensors > /dev/null 2>&1 || true; }
