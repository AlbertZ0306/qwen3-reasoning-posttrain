#!/usr/bin/env python3
"""汇总 ppo_mini_batch_size sweep。

判据：pg_clipfrac 落入 5-20%。低于 1% 说明 clip 从不触发，
E3 的 clip-higher 与 E4 的 GSPO/CISPO/GMPO 会退化成同一个东西。
"""
import os
import glob

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TB = os.path.expandvars("${PROJECT_DIR}/verl-v080/tensorboard_log")
TRAIN_BS = 128
TARGET = (0.05, 0.20)

rows = []
for mini in (32, 16, 8):
    ev = glob.glob(f"{TB}/*/sweep_mini_{mini}/events.out.tfevents*")
    rec = {"mini": mini, "ratio": TRAIN_BS // mini}
    if ev:
        ea = EventAccumulator(ev[0], size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        for key, tag in (("clipfrac", "actor/pg_clipfrac"), ("ppo_kl", "actor/ppo_kl"),
                         ("gnorm", "actor/grad_norm"), ("entropy", "actor/entropy"),
                         ("reward", "critic/rewards/mean"), ("step", "timing_s/step"),
                         ("upd", "timing_s/update_actor")):
            if tag in tags:
                v = [e.value for e in ea.Scalars(tag)][1:]   # 丢第 1 步（warmup）
                rec[key] = sum(v) / len(v) if v else None
    rows.append(rec)

f = lambda v, p=3: f"{v:.{p}%}" if v is not None else "-"
g = lambda v, p=1: f"{v:.{p}f}" if v is not None else "-"

print(f"{'mini':>6}{'比值':>6}{'更新/步':>9}{'pg_clipfrac':>13}{'ppo_kl':>11}"
      f"{'grad_norm':>11}{'entropy':>10}{'reward':>9}{'update(s)':>11}{'step(s)':>10}")
for r in rows:
    kl = f"{r['ppo_kl']:.2e}" if r.get("ppo_kl") is not None else "-"
    print(f"{r['mini']:>6}{r['ratio']:>6}{r['ratio']:>9}{f(r.get('clipfrac')):>13}{kl:>11}"
          f"{g(r.get('gnorm'), 3):>11}{g(r.get('entropy'), 4):>10}{g(r.get('reward'), 3):>9}"
          f"{g(r.get('upd')):>11}{g(r.get('step')):>10}")

ok = [r for r in rows if r.get("clipfrac") and TARGET[0] <= r["clipfrac"] <= TARGET[1]]
print()
if ok:
    best = min(ok, key=lambda r: r["ratio"])   # 满足条件里取最小比值（最保守）
    print(f"✅ 选定：ppo_mini_batch_size={best['mini']}（比值 {best['ratio']}），"
          f"pg_clipfrac={best['clipfrac']:.1%} 落入 {TARGET[0]:.0%}-{TARGET[1]:.0%}")
    print(f"   E2-E4 全部 13 个 run 锁死 train_batch_size=128 / "
          f"ppo_mini_batch_size={best['mini']}")
else:
    got = [r for r in rows if r.get("clipfrac")]
    if got:
        hi = max(got, key=lambda r: r["clipfrac"])
        print(f"⚠ 无一档落入 {TARGET[0]:.0%}-{TARGET[1]:.0%}，最高仅 "
              f"{hi['clipfrac']:.2%}（mini={hi['mini']}, 比值 {hi['ratio']}）")
        print("   含义：Qwen3-1.7B 在 lr=1e-6 下天然低漂移，clip 类算法差异会很微弱。")
        print("   后续需在 EXPERIMENT_PLAN 中重新论证 E4 的可行性，可选：")
        print("     a) 继续减小 mini（比值 32+），但会偏离所有论文口径")
        print("     b) 适度提高 lr（偏离论文公认的 1e-6，需单独验证稳定性）")
        print("     c) 承认该规模下 clip 类方法差异不可辨，把 E4 降级为负结果记录")
    else:
        print("无有效结果，检查 results/sweep_minibatch/*.log")
