#!/usr/bin/env python3
"""合并各行级分片的 pass rate 结果并汇总。

跨分片合并必须用**原始每题正确条数**重算，不能对百分比取平均——
各分片题数不同，直接平均会加权错误。
"""
import glob
import json
import os
import sys
from collections import defaultdict
from math import comb

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars("${PROJECT_DIR}/results/pass_rate")


def effective_at(counts, N, n):
    if n > N or not counts:
        return None
    denom = comb(N, n)
    acc = 0.0
    for c in counts:
        acc += 1.0 - (comb(c, n) / denom if c >= n else 0.0) \
                   - (comb(N - c, n) / denom if N - c >= n else 0.0)
    return acc / len(counts)


def pctl(lens, q):
    if not lens:
        return 0
    s = sorted(lens)
    return s[min(len(s) - 1, int(q * len(s)))]


def main():
    merged = defaultdict(lambda: {"strict": [], "lenient": [], "lens": [], "trunc": 0,
                                  "n": 16, "kind": "", "bucket": "", "level": ""})
    files = sorted(glob.glob(f"{OUT}/*__s*.json"))
    if not files:
        sys.exit("无分片结果，检查 *.log")
    for f in files:
        model = os.path.basename(f).split("__s")[0]
        try:
            recs = json.load(open(f))
        except Exception:
            continue  # 增量写盘时可能读到半截
        for r in recs:
            raw = r.get("_raw")
            if not raw:
                continue
            g = merged[(model, r["bucket"], str(r["level"]))]
            g["strict"] += raw["strict"]
            g["lenient"] += raw["lenient"]
            g["lens"] += raw["lens"]
            g["trunc"] += raw["trunc"]
            g["n"] = raw["n"]
            g["kind"], g["bucket"], g["level"] = r["kind"], r["bucket"], str(r["level"])

    rows = []
    for (model, bucket, level), g in merged.items():
        cs, cl, N = g["strict"], g["lenient"], g["n"]
        if not cs:
            continue
        rows.append({
            "model": model, "bucket": bucket, "kind": g["kind"], "level": level,
            "n_prompts": len(cs),
            "pass@1": sum(cs) / (len(cs) * N),
            "pass@1_lenient": sum(cl) / (len(cl) * N),
            "fmt_loss": sum(cl) / (len(cl) * N) - sum(cs) / (len(cs) * N),
            "all_fail": sum(1 for c in cs if c == 0) / len(cs),
            "all_pass": sum(1 for c in cs if c == N) / len(cs),
            "trunc": g["trunc"] / max(1, len(g["lens"])),
            "p50": pctl(g["lens"], 0.50), "p95": pctl(g["lens"], 0.95),
            "p99": pctl(g["lens"], 0.99),
            **{f"eff@{n}": effective_at(cs, N, n) for n in (4, 8, 16) if n <= N},
        })

    rows.sort(key=lambda r: (r["kind"], r["bucket"], r["model"], r["level"]))
    effk = [k for k in rows[0] if k.startswith("eff@")]
    print(f"{'模型':<24}{'数据集':<13}{'难度':<9}{'题数':>5}{'pass@1':>8}{'宽松':>8}"
          f"{'格式损失':>9}{'全错':>7}{'截断':>7}{'p95':>7}" + "".join(f"{k:>9}" for k in effk))
    cur = None
    for r in rows:
        if cur != (r["kind"], r["bucket"]):
            cur = (r["kind"], r["bucket"])
            print("-" * (97 + 9 * len(effk)))
        print(f"{r['model']:<24}{r['bucket']:<13}{r['level']:<9}{r['n_prompts']:>5}"
              f"{r['pass@1']:>8.1%}{r['pass@1_lenient']:>8.1%}{r['fmt_loss']:>9.1%}"
              f"{r['all_fail']:>7.1%}{r['trunc']:>7.1%}{r['p95']:>7}"
              + "".join(f"{r[k]:>9.1%}" for k in effk))

    with open(f"{OUT}/_merged.json", "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\n共 {len(rows)} 行，已写入 {OUT}/_merged.json")

    bad = [r for r in rows if r["trunc"] > 0.05]
    if bad:
        print(f"\n⚠ {len(bad)} 行截断率 >5%，pass@1 被低估：")
        for r in bad[:12]:
            print(f"    {r['model']:<24}{r['bucket']}/{r['level']}  截断={r['trunc']:.1%}  p95={r['p95']}")

    tr = [r for r in rows if r["kind"] == "train" and "eff@16" in r and r["n_prompts"] >= 20]
    if not tr:
        return

    # 纯 eff@16 排序有误导性：base 模型「大部分做错、偶尔做对」的高方差也能刷到 100%，
    # 但 pass@1 只有 20% 且截断严重，数字本身不可信。真正可用的组合要同时满足：
    #   pass@1 落在中段 + 截断可控 + 格式损失小
    OK_P1 = (0.30, 0.80)   # 太低=超纲/格式没通，太高=天花板
    MAX_TRUNC, MAX_FMT = 0.05, 0.15

    def why_not(r):
        if not OK_P1[0] <= r["pass@1"] <= OK_P1[1]:
            return f"pass@1 {r['pass@1']:.0%} 落在 {OK_P1[0]:.0%}-{OK_P1[1]:.0%} 之外"
        if r["trunc"] > MAX_TRUNC:
            return f"截断 {r['trunc']:.1%} 超标（数字被低估）"
        if r["fmt_loss"] > MAX_FMT:
            return f"格式损失 {r['fmt_loss']:.0%} 过大（reward 打不出来）"
        return None

    good = [r for r in tr if why_not(r) is None]
    print("\n✅ 可用训练组合（pass@1 30-80% + 截断<5% + 格式损失<15%，按 eff@16 降序）:")
    if good:
        for r in sorted(good, key=lambda r: -r["eff@16"]):
            print(f"    eff@16={r['eff@16']:6.1%}  pass@1={r['pass@1']:6.1%}  "
                  f"格式损失={r['fmt_loss']:5.1%}  {r['model']:<24}{r['bucket']}/{r['level']}")
    else:
        print("    （无）——放宽条件或换数据集")

    rej = sorted((r for r in tr if why_not(r)), key=lambda r: -r["eff@16"])[:8]
    print("\n❌ eff@16 高但不可用（照抄会踩坑）:")
    for r in rej:
        print(f"    eff@16={r['eff@16']:6.1%}  {r['model']:<24}{r['bucket']}/{r['level']:<9} "
              f"← {why_not(r)}")


if __name__ == "__main__":
    main()
