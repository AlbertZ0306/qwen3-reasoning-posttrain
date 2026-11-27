#!/usr/bin/env python3
"""Validate and aggregate the overnight reasoning-suite JSONL outputs."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MODELS = ("SFT-20k", "GRPO-100", "PPO-100", "DAPO-100")
DATASETS = (
    "math500",
    "aime24",
    "aime25",
    "amc23",
    "beyondaime",
    "hmmt25",
    "brumo25",
    "minervamath",
    "mmlupro_stem",
    "scibench",
    "olympiadbench",
)
SMALL_DATASETS = {"aime24", "aime25", "amc23", "beyondaime", "hmmt25", "brumo25"}


def percentile(values, quantile):
    values = sorted(values)
    if not values:
        return 0
    return values[min(len(values) - 1, int(quantile * len(values)))]


def majority(samples):
    correct = sum(bool(sample["correct"]) for sample in samples)
    return float(correct > len(samples) / 2)


def prompt_score(row, strict=False):
    key = "strict_correct" if strict else "correct"
    return sum(bool(sample[key]) for sample in row["samples"]) / len(row["samples"])


def bootstrap_ci(rows, iterations=5000, seed=0):
    if not rows:
        return None, None
    values = [prompt_score(row) for row in rows]
    rng = random.Random(seed)
    means = []
    for _ in range(iterations):
        means.append(sum(rng.choice(values) for _ in values) / len(values))
    means.sort()
    return means[int(0.025 * iterations)], means[min(iterations - 1, int(0.975 * iterations))]


def aggregate(model, dataset, group, rows):
    samples = [sample for row in rows for sample in row["samples"]]
    n_values = sorted({len(row["samples"]) for row in rows})
    avg = sum(bool(sample["correct"]) for sample in samples) / len(samples)
    strict = sum(bool(sample["strict_correct"]) for sample in samples) / len(samples)
    ci_low, ci_high = bootstrap_ci(rows) if dataset in SMALL_DATASETS and group == "all" else (None, None)
    return {
        "model": model,
        "dataset": dataset,
        "group": group,
        "n_prompts": len(rows),
        "n_samples": n_values[0] if len(n_values) == 1 else None,
        "avg@n": avg,
        "strict_avg@n": strict,
        "majority@n": sum(majority(row["samples"]) for row in rows) / len(rows),
        "pass@n": sum(any(sample["correct"] for sample in row["samples"]) for row in rows) / len(rows),
        "all_fail@n": sum(not any(sample["correct"] for sample in row["samples"]) for row in rows) / len(rows),
        "all_pass@n": sum(all(sample["correct"] for sample in row["samples"]) for row in rows) / len(rows),
        "truncation": sum(sample["finish_reason"] == "length" for sample in samples) / len(samples),
        "extraction_failure": sum(sample.get("score_error") == "extract" for sample in samples) / len(samples),
        "score_error": sum(bool(sample.get("score_error")) for sample in samples) / len(samples),
        "len_p50": percentile([sample["n_tokens"] for sample in samples], 0.50),
        "len_p95": percentile([sample["n_tokens"] for sample in samples], 0.95),
        "len_p99": percentile([sample["n_tokens"] for sample in samples], 0.99),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
    }


def rescore_extraction_failures(row):
    """Re-score explicit final answers missed by the generation-time extractor.

    Qwen3 can open a second <think> block after the template-provided one and
    still finish with a valid boxed answer. Raw text is authoritative, so merge
    applies the current deterministic scorer to extraction failures.
    """
    from eval_reasoning_suite import Record, score_output

    if "answer" not in row or "metadata" not in row:
        return 0
    record = Record(
        id=row["id"],
        dataset=row["dataset"],
        group=row["group"],
        question="",
        answer=row["answer"],
        scorer=row["scorer"],
        metadata=row["metadata"],
    )
    changed = 0
    for sample in row["samples"]:
        if sample.get("score_error") != "extract":
            continue
        score = score_output(sample["text"], record)
        if score["error"] != sample.get("score_error") or score["correct"] != sample.get("correct"):
            changed += 1
        sample["extracted"] = score["extracted"]
        sample["correct"] = bool(score["correct"])
        sample["strict_correct"] = bool(score["strict_correct"])
        sample["score_error"] = score["error"]
    return changed


def read_jsonl_files(paths):
    rows = {}
    duplicates = []
    errors = []
    rescored = 0
    for path in paths:
        with path.open(errors="replace") as handle:
            for line_no, line in enumerate(handle, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append({"file": str(path), "line": line_no, "error": str(exc)})
                    continue
                key = (row["model"], row["dataset"], row["id"])
                if key in rows:
                    duplicates.append({"key": list(key), "files": [rows[key]["_file"], str(path)]})
                    continue
                rescored += rescore_extraction_failures(row)
                row["_file"] = str(path)
                rows[key] = row
    return list(rows.values()), duplicates, errors, rescored


def load_manifests(path):
    result = {}
    for manifest in sorted(path.glob("*.json")):
        value = json.loads(manifest.read_text())
        result[value["dataset"]] = value
    return result


def import_math500(root, input_dir):
    source = root / "results/offline_eval_step100/all_algorithms_merged.json"
    source_rows = json.loads(source.read_text()) if source.exists() else []
    model_map = {"GRPO": "GRPO-100", "PPO": "PPO-100", "DAPO": "DAPO-100"}
    sft_source = input_dir / "math500" / "SFT-20k_merged.json"
    if sft_source.exists():
        source_rows.extend(json.loads(sft_source.read_text()))
        model_map["SFT-20k"] = "SFT-20k"
    imported = []
    for row in source_rows:
        imported.append(
            {
                "model": model_map[row["model"]],
                "dataset": "math500",
                "group": f"L{row['level']}",
                "n_prompts": row["n_prompts"],
                "n_samples": row["n"],
                "avg@n": row["pass@1"],
                "strict_avg@n": row["pass@1"],
                "majority@n": None,
                "pass@n": None,
                "all_fail@n": row["all_fail"],
                "all_pass@n": row["all_pass"],
                "truncation": row["trunc"],
                "extraction_failure": None,
                "score_error": None,
                "len_p50": row["len_p50"],
                "len_p95": row["len_p95"],
                "len_p99": row["len_p99"],
                "ci95_low": None,
                "ci95_high": None,
                "legacy_note": "avg@n imported from legacy field pass@1; raw samples unavailable",
            }
        )
    for model in dict.fromkeys(model_map.values()):
        parts = [row for row in imported if row["model"] == model]
        total_prompts = sum(row["n_prompts"] for row in parts)
        imported.append(
            {
                "model": model,
                "dataset": "math500",
                "group": "all",
                "n_prompts": total_prompts,
                "n_samples": 8,
                "avg@n": sum(row["avg@n"] * row["n_prompts"] for row in parts) / total_prompts,
                "strict_avg@n": sum(row["strict_avg@n"] * row["n_prompts"] for row in parts) / total_prompts,
                "majority@n": None,
                "pass@n": None,
                "all_fail@n": sum(row["all_fail@n"] * row["n_prompts"] for row in parts) / total_prompts,
                "all_pass@n": sum(row["all_pass@n"] * row["n_prompts"] for row in parts) / total_prompts,
                "truncation": sum(row["truncation"] * row["n_prompts"] for row in parts) / total_prompts,
                "extraction_failure": None,
                "score_error": None,
                "len_p50": None,
                "len_p95": None,
                "len_p99": None,
                "ci95_low": None,
                "ci95_high": None,
                "legacy_note": "weighted aggregate of legacy MATH500 level summaries",
            }
        )
    return imported


def write_csv(path, rows):
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    return "—" if value is None else f"{value:.2%}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows, duplicates, parse_errors, rescored = read_jsonl_files(sorted(args.input_dir.glob("**/*.jsonl")))
    manifests = load_manifests(args.manifest_dir)
    expected_by_dataset = {
        dataset: {record["id"] for record in manifest["records"]} for dataset, manifest in manifests.items()
    }
    actual = defaultdict(set)
    protocols = defaultdict(set)
    for row in raw_rows:
        actual[(row["model"], row["dataset"])].add(row["id"])
        protocols[(row["model"], row["dataset"])].add(json.dumps(row["protocol"], sort_keys=True))

    completeness = {
        "duplicates": duplicates,
        "parse_errors": parse_errors,
        "rescored_extraction_failures": rescored,
        "matrix": [],
    }
    for model in MODELS:
        for dataset in expected_by_dataset:
            if dataset == "math500":
                continue
            expected = expected_by_dataset[dataset]
            got = actual[(model, dataset)]
            completeness["matrix"].append(
                {
                    "model": model,
                    "dataset": dataset,
                    "expected": len(expected),
                    "actual": len(got),
                    "missing": sorted(expected - got),
                    "unexpected": sorted(got - expected),
                    "protocol_variants": len(protocols[(model, dataset)]),
                    "complete": expected == got and len(protocols[(model, dataset)]) == 1,
                }
            )
    completeness["all_complete"] = (
        not duplicates
        and not parse_errors
        and all(row["complete"] for row in completeness["matrix"])
    )
    (args.output_dir / "completeness.json").write_text(json.dumps(completeness, indent=2, ensure_ascii=False) + "\n")

    grouped = defaultdict(list)
    for row in raw_rows:
        row.pop("_file", None)
        grouped[(row["model"], row["dataset"], "all")].append(row)
        if row["group"] != "all":
            grouped[(row["model"], row["dataset"], row["group"])].append(row)
    summaries = []
    for (model, dataset, group), rows in sorted(grouped.items()):
        summaries.append(aggregate(model, dataset, group, rows))
    summaries.extend(import_math500(args.project_root, args.input_dir))
    summaries.sort(key=lambda row: (DATASETS.index(row["dataset"]), MODELS.index(row["model"]), row["group"]))

    (args.output_dir / "all_results.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n")
    comparison = [row for row in summaries if row["group"] == "all"]
    details = [row for row in summaries if row["group"] != "all"]
    write_csv(args.output_dir / "comparison.csv", comparison)
    write_csv(args.output_dir / "by_subject.csv", details)

    lookup = {(row["model"], row["dataset"]): row for row in comparison}
    lines = [
        "# Reasoning suite summary",
        "",
        "> `avg@n` is the mean correctness over n samples per prompt; it is not greedy pass@1.",
        "",
        f"Completeness gate: **{'PASS' if completeness['all_complete'] else 'PARTIAL / FAIL'}**",
        "",
        "| Dataset | SFT-20k | GRPO-100 | PPO-100 | DAPO-100 |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        values = [lookup.get((model, dataset)) for model in MODELS]
        if not any(values):
            continue
        lines.append("| " + dataset + " | " + " | ".join(fmt(value["avg@n"]) if value else "—" for value in values) + " |")
    lines.extend(["", "## Absolute gain over SFT-20k", "", "| Dataset | GRPO | PPO | DAPO |", "|---|---:|---:|---:|"])
    for dataset in DATASETS:
        baseline = lookup.get(("SFT-20k", dataset))
        if not baseline:
            continue
        gains = []
        for model in MODELS[1:]:
            value = lookup.get((model, dataset))
            gains.append("—" if not value else f"{(value['avg@n'] - baseline['avg@n']) * 100:+.2f} pp")
        lines.append(f"| {dataset} | " + " | ".join(gains) + " |")
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")

    print(f"raw prompts={len(raw_rows)} summaries={len(summaries)}")
    print(f"completeness={'PASS' if completeness['all_complete'] else 'PARTIAL/FAIL'}")
    print(args.output_dir / "summary.md")
    if not completeness["all_complete"] and not args.allow_partial:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
