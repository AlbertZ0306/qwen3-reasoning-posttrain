#!/usr/bin/env bash
# 等 E1 跑完再启动 sweep，避免抢卡
while pgrep -f "[m]ain_ppo" > /dev/null; do sleep 60; done
sleep 60   # 等 vLLM EngineCore 子进程退干净、显存释放
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 15
bash ${PROJECT_DIR}/scripts/sweep_gpu_mem_util.sh
