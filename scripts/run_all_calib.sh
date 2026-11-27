#!/usr/bin/env bash
wait_free() {
  while pgrep -f "[m]ain_ppo" > /dev/null; do sleep 60; done
  sleep 45
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  sleep 15
}
R=${PROJECT_DIR}
wait_free; bash $R/scripts/sweep_gpu_mem_util.sh
wait_free; bash $R/scripts/sweep_minibatch_ratio.sh
echo "==== 全部标定实验完成 ===="
