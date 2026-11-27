#!/usr/bin/env bash
# 串行队列：等前一个 verl 任务结束再启动下一个
wait_free() {
  while pgrep -f "[m]ain_ppo" > /dev/null; do sleep 60; done
  sleep 45
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  sleep 15
}
wait_free; bash ${PROJECT_DIR}/scripts/sweep_minibatch_ratio.sh
