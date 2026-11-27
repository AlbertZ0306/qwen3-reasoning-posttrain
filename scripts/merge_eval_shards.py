#!/usr/bin/env python3
"""Merge measure_pass_rate.py JSON shards for one model using raw per-prompt stats."""

import argparse
import glob
import json
from collections import defaultdict
from math import comb
from pathlib import Path


def effective_at(counts, total, draws):
    if draws > total or not counts:
        return None
    denominator = comb(total, draws)
    return sum(
        1.0
        - (comb(correct, draws) / denominator if correct >= draws else 0.0)
        - (comb(total - correct, draws) / denominator if total - correct >= draws else 0.0)
        for correct in counts
    ) / len(counts)


def percentile(values, quantile):
    values = sorted(values)
    return values[min(len(values) - 1, int(quantile * len(values)))] if values else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    grouped = defaultdict(lambda: {"strict": [], "lenient": [], "lens": [], "trunc": 0, "n": 0, "kind": ""})
    files = sorted(glob.glob(args.input_glob))
    if not files:
        raise SystemExit(f"No shard files match {args.input_glob}")

    for filename in files:
        for row in json.loads(Path(filename).read_text()):
            raw = row.get("_raw")
            if not raw:
                continue
            key = (row["bucket"], str(row["level"]))
            item = grouped[key]
            item["strict"].extend(raw["strict"])
            item["lenient"].extend(raw["lenient"])
            item["lens"].extend(raw["lens"])
            item["trunc"] += raw["trunc"]
            item["n"] = raw["n"]
            item["kind"] = row["kind"]

    result = []
    for (bucket, level), item in grouped.items():
        strict, lenient, lengths, total = item["strict"], item["lenient"], item["lens"], item["n"]
        pass1 = sum(strict) / (len(strict) * total)
        pass1_lenient = sum(lenient) / (len(lenient) * total)
        result.append(
            {
                "model": args.model,
                "bucket": bucket,
                "kind": item["kind"],
                "level": level,
                "n_prompts": len(strict),
                "n": total,
                "pass@1": pass1,
                "pass@1_lenient": pass1_lenient,
                "fmt_loss": pass1_lenient - pass1,
                "all_fail": sum(value == 0 for value in strict) / len(strict),
                "all_pass": sum(value == total for value in strict) / len(strict),
                "trunc": item["trunc"] / len(lengths),
                "len_p50": percentile(lengths, 0.50),
                "len_p95": percentile(lengths, 0.95),
                "len_p99": percentile(lengths, 0.99),
                **{f"eff@{draws}": effective_at(strict, total, draws) for draws in (4, 8) if draws <= total},
            }
        )

    result.sort(key=lambda row: (row["bucket"], row["level"]))
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Merged {len(files)} shards into {args.output}")
    for row in result:
        print(
            f"{row['model']:5} {row['bucket']}/{row['level']:<7} n={row['n_prompts']:3} "
            f"pass@1={row['pass@1']:6.2%} trunc={row['trunc']:6.2%} "
            f"p50/p95={row['len_p50']}/{row['len_p95']}"
        )


if __name__ == "__main__":
    main()
