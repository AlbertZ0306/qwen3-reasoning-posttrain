#!/usr/bin/env python3
"""汇总 gpu_memory_utilization sweep 结果。

只比 timing_s/gen —— 这是该参数唯一影响的量。step 会跟着变，但也受
update_actor 波动干扰，所以以 gen 为准。第 1 步含 warmup，一律丢弃。
"""
import glob
import os
import re

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TB = os.path.expandvars("${PROJECT_DIR}/verl-v080/tensorboard_log")
LOG = os.path.expandvars("${PROJECT_DIR}/results/sweep_gpumem")

OOM_PAT = re.compile(
    r"out of memory|OutOfMemoryError|No available memory for the cache blocks|"
    r"Free memory on device", re.I)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


rows = []
for util in ("0.5", "0.7", "0.8", "0.9"):
    exp = f"sweep_gpumem_{util}"
    rec = {"util": util, "gen": None, "step": None, "upd": None, "kv": None, "status": "未跑"}

    logf = f"{LOG}/{exp}.log"
    if os.path.exists(logf):
        txt = open(logf, errors="ignore").read()
        rec["status"] = "OOM" if OOM_PAT.search(txt) else "OK"
        kv = re.findall(r"GPU KV cache size: ([\d,]+) tokens", txt)
        if kv:
            rec["kv"] = int(kv[0].replace(",", ""))

    ev = glob.glob(f"{TB}/*/{exp}/events.out.tfevents*")
    if ev:
        ea = EventAccumulator(ev[0], size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        for key, tag in (("gen", "timing_s/gen"), ("step", "timing_s/step"),
                         ("upd", "timing_s/update_actor")):
            if tag in tags:
                vals = [e.value for e in ea.Scalars(tag)][1:]   # 丢第 1 步
                rec[key] = mean(vals)
        if rec["gen"] is not None:
            rec["status"] = "OK"
    rows.append(rec)

base = next((r["gen"] for r in rows if r["util"] == "0.5" and r["gen"]), None)

print(f"{'util':>6}{'状态':>7}{'KV cache(tok)':>15}{'gen(s)':>10}{'update(s)':>11}"
      f"{'step(s)':>10}{'gen 提速':>10}")
for r in rows:
    kv = f"{r['kv']:,}" if r["kv"] else "-"
    g = f"{r['gen']:.1f}" if r["gen"] else "-"
    u = f"{r['upd']:.1f}" if r["upd"] else "-"
    s = f"{r['step']:.1f}" if r["step"] else "-"
    sp = f"{base / r['gen']:.2f}x" if (base and r["gen"]) else "-"
    print(f"{r['util']:>6}{r['status']:>7}{kv:>15}{g:>10}{u:>11}{s:>10}{sp:>10}")

ok = [r for r in rows if r["status"] == "OK" and r["gen"]]
if ok:
    best = min(ok, key=lambda r: r["gen"])
    print(f"\n最快：util={best['util']}  gen={best['gen']:.1f}s")
    if base:
        save = (base - best["gen"]) / base
        print(f"相对 0.5 省下 {save:.1%} 的生成时间")
        print(f"按 100 步/run × 13 run 估算，可省 "
              f"{(base - best['gen']) * 100 * 13 / 3600:.1f} GPU-小时")
oom = [r["util"] for r in rows if r["status"] == "OOM"]
if oom:
    print(f"\n⚠ OOM: util={', '.join(oom)} —— 不可用")
print("\n注：只比 gen（该参数唯一影响的量）。第 1 步含 warmup 已丢弃。")
