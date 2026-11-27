#!/usr/bin/env python3
"""从 OpenR1-Math-220k 切出冷启动 SFT 三档（1k / 5k / 20k）。

设计要点（依据 docs/BASE_SFT_ROADMAP.md §1、§2）：

1. **保留 <think> 内容**，按长度过滤而非剥除。
   剥掉 think 只剩 515 token 的答案摘要，教的是格式不是推理，
   失去 R1 式冷启动的意义。

2. **长度阈值 4096**（assistant 内容的 token 数）。
   实测保留率 42.5% ≈ 39,870 条，抽三档绰绰有余。
   过滤后模型的自然输出长度约 2000，RL 阶段 max_response_length=8192
   有 4 倍余量（E1b 实测 RL 中长度会涨 36%）。
   ⚠ 已知偏差：难题的推理更长，按长度过滤会偏向较简单的题。
      三档用同一套口径，故档间差异仍纯粹来自数据量。

3. **质量过滤**（v2 对齐文献口径）。
   同期四篇用 Qwen3-1.7B-Base 做 SFT 的工作里，`Many Faces of OPD` (2605.11182)
   附录 A.23 把过滤规则写得最全，三条：答案错的、缺 `\\boxed{}` 的、重复退化的
   （重复行 / 重复 n-gram / 连续重复片段）。v1 只做了第一条。

   补上后两条的直接动机：修完 ckpt 的 eos 配置后，实测仍有约 1/16 的生成是
   退化的（开口即 `<|im_end|>`）。论文在**数据侧**解决这个问题。

4. **嵌套抽样**：1k ⊂ 5k ⊂ 20k，固定 seed。
   若三档独立随机抽，差异里会混入样本选择的方差；
   嵌套后 5k 相对 1k 的增量就纯粹是「多了 4k 条数据」。
"""

import argparse
import glob
import json
import os
import random
import shutil
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

SRC = os.path.expandvars("${DATA_DIR}/openr1_math/data/*.parquet")
OUT = os.path.expandvars("${DATA_DIR}/sft_coldstart")
MODEL = os.path.expandvars("${MODEL_DIR}/Qwen3-1.7B-Base")


def degenerate(text: str) -> str | None:
    """返回退化原因，正常样本返回 None。阈值取得保守——宁可漏杀不可错杀，
    因为 OpenR1 已经过一轮筛选，这里主要抓漏网的病态样本。"""
    if "\\boxed{" not in text:
        return "no_boxed"

    # ① 重复行：长度 >=20 的非空行里，重复占比过高
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if len(ln) >= 20]
    if len(lines) >= 10:
        dup = 1.0 - len(set(lines)) / len(lines)
        if dup > 0.3:
            return "dup_lines"

    # ② 连续重复：同一行连着出现 >=5 次
    run, prev = 1, None
    for ln in lines:
        run = run + 1 if ln == prev else 1
        if run >= 5:
            return "consecutive_repeat"
        prev = ln

    # ③ 重复 n-gram：20-gram 的去重率过低（整段在打转）
    words = text.split()
    if len(words) >= 400:
        grams = [" ".join(words[i : i + 20]) for i in range(len(words) - 19)]
        if len(set(grams)) / len(grams) < 0.7:
            return "repeated_ngram"
        # 单个 20-gram 出现 >=5 次
        if Counter(grams).most_common(1)[0][1] >= 5:
            return "repeated_ngram"

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=4096, help="assistant 内容 token 上限")
    ap.add_argument("--sizes", default="1000,5000,20000")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    sizes = sorted(int(x) for x in args.sizes.split(","))

    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)

    files = sorted(glob.glob(SRC))
    print(f"读取 {len(files)} 个 parquet ...")
    kept, stat = [], Counter()

    for f in files:
        t = pq.read_table(f, columns=["messages", "correctness_count"])
        msgs = t.column("messages").to_pylist()
        cc = t.column("correctness_count").to_pylist()
        stat["total"] += len(msgs)
        # 先按质量筛，再算 token（tokenize 很贵，能少算就少算）
        cand = [m for m, c in zip(msgs, cc) if (c or 0) >= 1]
        stat["no_correct"] += len(msgs) - len(cand)
        # 退化过滤在 tokenize 之前，纯字符串操作，更便宜
        good = []
        for m in cand:
            why = degenerate(m[1]["content"])
            if why:
                stat[why] += 1
            else:
                good.append(m)
        if not good:
            continue
        lens = tok([m[1]["content"] for m in good], add_special_tokens=False)["input_ids"]
        for m, ids in zip(good, lens):
            if len(ids) <= args.max_len:
                kept.append({"messages": m, "_len": len(ids)})
            else:
                stat["too_long"] += 1
        print(f"  {os.path.basename(f)}  累计保留 {len(kept):,}")

    print(f"\n总计 {stat['total']:,}")
    for k, label in [("no_correct", "答案未通过 Math-Verify"), ("no_boxed", "缺 \\boxed{}"),
                     ("dup_lines", "重复行"), ("consecutive_repeat", "连续重复"),
                     ("repeated_ngram", "重复 n-gram"), ("too_long", f"超长(>{args.max_len})")]:
        if stat[k]:
            print(f"  剔除 {label:<24} {stat[k]:>8,}  ({stat[k] / stat['total'] * 100:5.2f}%)")
    print(f"  **保留 {len(kept):,}**  ({len(kept) / stat['total'] * 100:.1f}%)")

    if len(kept) < max(sizes):
        raise SystemExit(f"保留量 {len(kept)} < 最大档 {max(sizes)}，请放宽 --max-len")

    # 旧版数据归档，保证 v1 的三次 SFT 仍可复现
    v1 = f"{OUT}/v1"
    if os.path.exists(f"{OUT}/manifest.json") and not os.path.exists(v1):
        os.makedirs(v1, exist_ok=True)
        for p in glob.glob(f"{OUT}/*.parquet") + [f"{OUT}/manifest.json"]:
            shutil.move(p, os.path.join(v1, os.path.basename(p)))
        print(f"\n旧数据已归档到 {v1}/（v1 的三次 SFT 据此可复现）")

    random.Random(args.seed).shuffle(kept)
    manifest = {"version": "v2",
                "source": "open-r1/OpenR1-Math-220k (default/verified)",
                "max_len": args.max_len, "seed": args.seed,
                "filter": "correctness_count>=1 + 无退化(boxed/重复行/连续重复/重复n-gram) + assistant token<=max_len",
                "filter_stats": dict(stat),
                "changed_from_v1": "新增退化过滤三条，对齐 Many Faces of OPD (2605.11182) 附录 A.23",
                "nested": True, "arms": {}}

    for n in sizes:  # 嵌套：前 n 条，故 1k ⊂ 5k ⊂ 20k
        sub = kept[:n]
        L = sorted(x["_len"] for x in sub)
        tbl = pa.table({"messages": [x["messages"] for x in sub]})
        path = f"{OUT}/train_{n // 1000}k.parquet"
        pq.write_table(tbl, path)
        at = lambda q: L[min(len(L) - 1, int(q * len(L)))]
        info = {"path": path, "n": n, "tokens": sum(L),
                "p50": at(.5), "p95": at(.95), "p99": at(.99), "max": L[-1]}
        manifest["arms"][f"{n // 1000}k"] = info
        print(f"  {os.path.basename(path):<18} {n:>6} 条  "
              f"assistant token 总量 {sum(L):>10,}  p50={at(.5)} p95={at(.95)} max={L[-1]}")

    with open(f"{OUT}/manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(f"\n已写入 {OUT}/  （manifest.json 记录了完整口径，便于复现）")


if __name__ == "__main__":
    main()
