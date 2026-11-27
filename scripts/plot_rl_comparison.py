#!/usr/bin/env python3
"""Parse verl step logs and plot the completed GRPO/DAPO runs.

Outputs:
  results/analysis/grpo_dapo_metrics.csv
  results/analysis/grpo_dapo_validation.csv
  results/analysis/grpo_dapo_comparison.png
  results/analysis/grpo_dapo_comparison.svg
"""

import os
import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DEFAULT_GRPO = Path(
    "/tmp/ray/session_2026-08-27_09-28-35_683599_841012/logs/"
    "worker-ee077afe33583cd16fe3a176d2d9f22ccac8a5de917ae4aafabfeace-01000000-849496.out"
)
DEFAULT_DAPO = Path(
    "/tmp/ray/session_2026-08-27_23-42-44_314881_2247835/logs/"
    "worker-fc8d2e27e96b4209587a4a22b5b7615d8f7ae679762f9d6a85e5b2df-01000000-2256470.out"
)

STEP_LINE = re.compile(r"^step:(\d+) - (.*)$", re.MULTILINE)
FLOAT = r"(?:np\.float64\()?([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)"
METRICS = {
    "reward": "critic/rewards/mean",
    "entropy": "actor/entropy",
    "pg_clipfrac": "actor/pg_clipfrac",
    "ppo_kl": "actor/ppo_kl",
    "response_mean": "response_length/mean",
    "response_clip_ratio": "response_length/clip_ratio",
    "grad_norm": "actor/grad_norm",
    "step_time": "timing_s/step",
    "gen_time": "timing_s/gen",
}


def value(text: str, key: str):
    match = re.search(re.escape(key) + ":" + FLOAT, text)
    return float(match.group(1)) if match else None


def parse(path: Path, algorithm: str):
    text = path.read_text(errors="ignore")
    rows, validation = [], []
    for match in STEP_LINE.finditer(text):
        step = int(match.group(1))
        payload = match.group(2)
        if step > 0:
            row = {"algorithm": algorithm, "step": step}
            row.update({name: value(payload, key) for name, key in METRICS.items()})
            if row["reward"] is not None:
                rows.append(row)
        val = value(payload, "val-core/HuggingFaceH4/MATH-500/acc/mean@4")
        if val is not None:
            validation.append({"algorithm": algorithm, "step": step, "math500_mean_at_4": val})
    return rows, validation


def write_csv(path: Path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(metrics, validations, output: Path):
    colors = {"GRPO": "#2a78d6", "DAPO": "#eb6834"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    specs = [
        ("validation", "MATH500 mean@4", True),
        ("reward", "Training reward mean", False),
        ("entropy", "Actor entropy", False),
        ("response_mean", "Mean response length", False),
        ("response_clip_ratio", "Response truncation rate", True),
        ("pg_clipfrac", "Policy clip fraction", True),
    ]

    for ax, (key, title, percent) in zip(axes.flat, specs):
        source = validations if key == "validation" else metrics
        y_key = "math500_mean_at_4" if key == "validation" else key
        for algorithm in ("GRPO", "DAPO"):
            subset = [row for row in source if row["algorithm"] == algorithm and row.get(y_key) is not None]
            if not subset:
                continue
            ax.plot(
                [row["step"] for row in subset],
                [row[y_key] for row in subset],
                color=colors[algorithm],
                linewidth=2,
                marker="o" if key == "validation" else None,
                markersize=5,
                label=algorithm,
            )
            last = subset[-1]
            label = f"{last[y_key]:.1%}" if percent else f"{last[y_key]:.3g}"
            ax.annotate(label, (last["step"], last[y_key]), xytext=(5, 4), textcoords="offset points", fontsize=8)
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
        ax.set_xlabel("Global step")
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c3c2b7")
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        if key == "response_clip_ratio":
            ax.axhline(0.05, color="#898781", linewidth=1, label="5% threshold")
        if key == "pg_clipfrac":
            ax.set_ylim(bottom=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.958))
    fig.suptitle("GRPO vs DAPO — 20k SFT, balanced L1–L4 curriculum", fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.5, 0.015, "Same model/data/n=8/16k cap; DAPO additionally uses no actor KL, dynamic filtering, and asymmetric clipping.", ha="center", fontsize=9, color="#52514e")
    fig.subplots_adjust(top=0.91, bottom=0.085, left=0.06, right=0.985, hspace=0.30, wspace=0.23)
    fig.savefig(output.with_suffix(".png"), dpi=180, facecolor="#fcfcfb")
    fig.savefig(output.with_suffix(".svg"), facecolor="#fcfcfb")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grpo-log", type=Path, default=DEFAULT_GRPO)
    parser.add_argument("--dapo-log", type=Path, default=DEFAULT_DAPO)
    parser.add_argument("--output-dir", type=Path, default=Path(os.path.expandvars("${PROJECT_DIR}/results/analysis")))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grpo, grpo_val = parse(args.grpo_log, "GRPO")
    dapo, dapo_val = parse(args.dapo_log, "DAPO")
    if not grpo or not dapo or not grpo_val or not dapo_val:
        raise RuntimeError("Could not parse both training and validation series from the supplied logs")

    metrics, validations = grpo + dapo, grpo_val + dapo_val
    write_csv(args.output_dir / "grpo_dapo_metrics.csv", metrics)
    write_csv(args.output_dir / "grpo_dapo_validation.csv", validations)
    plot(metrics, validations, args.output_dir / "grpo_dapo_comparison")
    print(f"Parsed {len(grpo)} GRPO and {len(dapo)} DAPO steps")
    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
