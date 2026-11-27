#!/usr/bin/env python3
"""测量模型在各数据集/难度档上的 pass rate 与 GRPO 有效样本率。

关键指标不是 pass@1，而是 effective rate：一个 prompt 采 n 条后
0 < 正确数 < n 的比例。只有这些 prompt 在 GRPO 下产生非零 advantage。
全对 / 全错的组梯度恒为 0，是纯粹的算力浪费。

采样条件刻意对齐 RL rollout（temperature=1.0, top_p=1.0），
否则测出来的数字不能预测训练时的梯度信号。

用法:
    python measure_pass_rate.py --model /path/to/model --n 8 --limit 300
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import pyarrow.parquet as pq

DATA = os.path.expandvars("${DATA_DIR}")

# (名称, parquet 路径, 分档列, 用途)
#   train = 选训练集用，看「有效率」
#   eval  = 评测基线用，看 pass@1 会不会饱和
BUCKETS = [
    ("math_train",  f"{DATA}/math/train.parquet",         "level", "train"),
    ("dapo17k",     f"{DATA}/dapo/dapo-math-17k.parquet",  None,   "train"),
    ("gsm8k_train", f"{DATA}/gsm8k/train.parquet",         None,   "train"),
    ("math500",     f"{DATA}/math500/test.parquet",       "level", "eval"),
    ("aime24",      f"{DATA}/dapo/aime-2024.parquet",      None,   "eval"),
    ("gsm8k_test",  f"{DATA}/gsm8k/test.parquet",          None,   "eval"),
]


def load_bucket(path, bucket_col, limit, seed=0):
    """读 parquet，按唯一 prompt 去重（DAPO/AIME 的 parquet 有大量重复行），再抽样。"""
    t = pq.read_table(path)
    cols = t.column_names
    prompts = t.column("prompt").to_pylist()
    rms = t.column("reward_model").to_pylist()
    dss = t.column("data_source").to_pylist()
    levels = t.column(bucket_col).to_pylist() if bucket_col in cols else [None] * len(prompts)

    seen, rows = set(), []
    for p, rm, ds, lv in zip(prompts, rms, dss, levels):
        key = json.dumps(p, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        gt = rm["ground_truth"] if isinstance(rm, dict) else dict(rm)["ground_truth"]
        rows.append({"prompt": p, "ground_truth": gt, "data_source": ds, "level": lv})

    if limit and len(rows) > limit:
        import random

        random.Random(seed).shuffle(rows)
        # 有分档时按档均匀抽，避免难档被稀释
        if bucket_col in cols:
            by = defaultdict(list)
            for r in rows:
                by[r["level"]].append(r)
            per = max(1, limit // max(1, len(by)))
            rows = [r for v in by.values() for r in v[:per]]
        else:
            rows = rows[:limit]
    return rows


def make_scorers():
    """返回 (strict, lenient) 两个打分函数。

    strict  = verl 默认口径，也就是 RL 训练时真实拿到的 reward。
              GSM8K 要求 `#### <数字>` 紧邻，Qwen3 常写成 `#### Final Answer: 72` 而拿 0 分。
    lenient = 只看答案对不对，不管格式。代表模型的能力上限。

    两者之差 = 「格式损失」。这个差值就是冷启动 / 格式奖励的价值量化：
    差值大 => 模型会做但不按格式答 => RL 起步时 reward 全 0，梯度为零，必须先解决格式。
    """
    from verl.utils.reward_score import default_compute_score
    from verl.utils.reward_score import gsm8k as gsm8k_scorer

    def strict(ds, text, gt):
        try:
            s = default_compute_score(ds, text, gt)
            return float(s.get("score", 0.0) if isinstance(s, dict) else s)
        except Exception:
            return 0.0

    def lenient(ds, text, gt):
        if ds == "openai/gsm8k":
            try:
                return float(gsm8k_scorer.compute_score(text, gt, method="flexible"))
            except Exception:
                return 0.0
        try:
            from verl.utils.reward_score import math_verify as mv

            s = mv.compute_score(text, gt)
            return float(s.get("score", 0.0) if isinstance(s, dict) else s)
        except Exception:
            return strict(ds, text, gt)

    return strict, lenient


def pctl(lens):
    """生成长度分位数。定 max_tokens / max_response_length 要看 p95/p99，不是均值。"""
    if not lens:
        return {"len_p50": 0, "len_p95": 0, "len_p99": 0, "len_max": 0}
    s = sorted(lens)
    at = lambda q: s[min(len(s) - 1, int(q * len(s)))]
    return {"len_p50": at(0.50), "len_p95": at(0.95), "len_p99": at(0.99), "len_max": s[-1]}


def effective_at(counts, N, n):
    """由 N 次采样的正确数，精确推出子采样 n 次时的有效率（超几何分布）。

    一次 n=16 的实测，可以免费换算出 n=4/8/16 三档的有效率，不用重跑。
    有效 = 该 prompt 的 n 条 rollout 里既有对也有错（GRPO advantage 非零）。
    """
    from math import comb

    if n > N:
        return None
    denom = comb(N, n)
    acc = 0.0
    for c in counts:
        p_all_pass = comb(c, n) / denom if c >= n else 0.0
        p_all_fail = comb(N - c, n) / denom if N - c >= n else 0.0
        acc += 1.0 - p_all_pass - p_all_fail
    return acc / len(counts) if counts else 0.0


def build_texts(rows, tokenizer, enable_thinking):
    texts = []
    for r in rows:
        msgs = r["prompt"]
        if isinstance(msgs, str):
            texts.append(msgs)
            continue
        try:
            # Qwen3 的 chat_template 支持 enable_thinking；不支持的模板忽略该 kwarg
            kw = {}
            if "enable_thinking" in (getattr(tokenizer, "chat_template", None) or ""):
                kw["enable_thinking"] = enable_thinking
            texts.append(
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            )
        except TypeError:
            texts.append(
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )
        except Exception:
            texts.append("\n".join(m["content"] for m in msgs))
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=8, help="每题采样数，对齐 rollout.n")
    ap.add_argument("--limit", type=int, default=300, help="每个数据集抽多少唯一题")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0, help="对齐 RL rollout")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--buckets", default="", help="逗号分隔，默认全跑")
    ap.add_argument("--shard", default="0/1", help="行级分片 i/N：把每个 bucket 的题按 i%N 切开")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sys.path.insert(0, os.path.expandvars("${PROJECT_DIR}/verl-v080"))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    score_strict, score_lenient = make_scorers()

    want = set(args.buckets.split(",")) if args.buckets else None
    buckets = [b for b in BUCKETS if want is None or b[0] in want]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=max(4096, args.max_tokens + 1024),
        trust_remote_code=True,
        seed=0,
    )
    sp = SamplingParams(
        n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens
    )

    SUB_N = [n for n in (4, 8, 16) if n <= args.n]
    report = []
    for name, path, bcol, kind in buckets:
        if not os.path.exists(path):
            print(f"[skip] {name}: {path} 不存在")
            continue
        rows = load_bucket(path, bcol, args.limit)
        si, sn = (int(x) for x in args.shard.split("/"))
        if sn > 1:
            rows = [r for j, r in enumerate(rows) if j % sn == si]
        texts = build_texts(rows, tok, args.enable_thinking)
        print(f"\n[{name}/{kind}] {len(rows)} 唯一题 × n={args.n} ...", flush=True)
        outs = llm.generate(texts, sp)

        # per-level 收集每题的正确条数 + 截断/长度诊断
        # 截断会伪装成答错（超长被砍 -> 0 分 -> 全错率虚高 -> 误判数据集太难），
        # 所以必须把截断率报出来，高了就说明 max_tokens 给小了，数字不可信。
        counts, counts_len = defaultdict(list), defaultdict(list)
        diag = defaultdict(lambda: {"trunc": 0, "lens": []})
        for r, o in zip(rows, outs):
            k = r["level"] or "all"
            d = diag[k]
            cs_, cl_ = 0, 0
            for cand in o.outputs:
                cs_ += 1 if score_strict(r["data_source"], cand.text, r["ground_truth"]) > 0 else 0
                cl_ += 1 if score_lenient(r["data_source"], cand.text, r["ground_truth"]) > 0 else 0
                d["lens"].append(len(cand.token_ids))
                if cand.finish_reason == "length":
                    d["trunc"] += 1
            counts[k].append(cs_)
            counts_len[k].append(cl_)

        for k in sorted(counts):
            cs, cl = counts[k], counts_len[k]
            N, d = args.n, diag[k]
            p1s = sum(cs) / (len(cs) * N)
            p1l = sum(cl) / (len(cl) * N)
            rec = {
                "bucket": name, "kind": kind, "level": k, "n_prompts": len(cs),
                "pass@1": round(p1s, 4),               # strict = RL 实际 reward
                "pass@1_lenient": round(p1l, 4),       # lenient = 能力上限
                "fmt_loss": round(p1l - p1s, 4),       # 格式损失
                "all_pass": round(sum(1 for c in cs if c == N) / len(cs), 4),
                "all_fail": round(sum(1 for c in cs if c == 0) / len(cs), 4),
                "trunc": round(d["trunc"] / len(d["lens"]), 4),
                **pctl(d["lens"]),
                "_raw": {"n": N, "strict": cs, "lenient": cl,
                         "trunc": d["trunc"], "lens": d["lens"]},
            }
            for n in SUB_N:
                rec[f"eff@{n}"] = round(effective_at(cs, N, n), 4)
                rec[f"eff_len@{n}"] = round(effective_at(cl, N, n), 4)
            report.append(rec)
            effs = "  ".join(f"eff@{n}={rec[f'eff@{n}']:5.1%}" for n in SUB_N)
            warn = "  ⚠截断偏高" if rec["trunc"] > 0.05 else ""
            warn += "  ⚠格式损失大" if rec["fmt_loss"] > 0.15 else ""
            if args.out:
                with open(args.out, "w") as fh:
                    json.dump(report, fh, ensure_ascii=False)
            print(f"  {str(k):12s} pass@1={p1s:6.1%}(宽{p1l:6.1%} 差{rec['fmt_loss']:+5.1%})  "
                  f"全错={rec['all_fail']:5.1%}  截断={rec['trunc']:5.1%}  "
                  f"p50/p95/p99={rec['len_p50']}/{rec['len_p95']}/{rec['len_p99']}"
                  f"  |  {effs}{warn}", flush=True)

    hdr_eff = "".join(f"{'eff@'+str(n):>9}" for n in SUB_N)
    print("\n" + "=" * (60 + 9 * len(SUB_N)))
    print(f"模型: {args.model}")
    print(f"n={args.n}  temp={args.temperature}  top_p={args.top_p}  max_tokens={args.max_tokens}")
    print("=" * (60 + 9 * len(SUB_N)))
    print(f"{'数据集':<13}{'用途':<7}{'难度':<11}{'题数':>6}{'pass@1':>9}{'全对':>7}"
          f"{'全错':>7}{'截断':>7}{'宽松':>8}{'格式损失':>9}{'p95':>6}{'p99':>6}{hdr_eff}")
    for r in report:
        effs = "".join(f"{r[f'eff@{n}']:>9.1%}" for n in SUB_N)
        print(f"{r['bucket']:<13}{r['kind']:<7}{str(r['level']):<11}{r['n_prompts']:>6}"
              f"{r['pass@1']:>8.1%}{r['all_pass']:>7.1%}{r['all_fail']:>7.1%}"
              f"{r['trunc']:>7.1%}{r['pass@1_lenient']:>8.1%}{r['fmt_loss']:>9.1%}"
              f"{r['len_p95']:>6}{r['len_p99']:>6}{effs}")
    if report:
        p99 = max(r["len_p99"] for r in report)
        print(f"\n长度建议: 全局 p99 = {p99} tokens -> "
              f"max_tokens / max_response_length 取 {((p99 * 3 // 2) + 511) // 512 * 512} 较稳妥（p99 × 1.5 向上取整到 512）")
    bad = [r for r in report if r["trunc"] > 0.05]
    if bad:
        print(f"\n⚠ 有 {len(bad)} 档截断率 >5%，这些行的 pass@1/有效率被低估了"
              f"（截断 -> 0 分 -> 伪装成答错）。调大 --max-tokens 重测这几档。")
    print("""
读法:
  train 行看 eff@n —— 该档下有多少比例的 prompt 能产生非零 GRPO advantage。
       越高越值得训。< 30% 说明大半算力在跑零梯度的组。
  eval  行看 pass@1 —— 太高(>85%)说明评测已饱和，算法差异会被天花板抹平。
  eff@4/8/16 是从一次 n 采样精确换算的（超几何），直接对应你要设的 rollout.n。
  截断率 >5% 的行不可信，先调大 max_tokens。均长可用来定训练的 max_response_length。""")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
