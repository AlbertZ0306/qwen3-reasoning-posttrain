#!/usr/bin/env python3
"""Parse and visualize the current PPO run, including critic diagnostics."""

import os
import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DEFAULT_LOG = Path(
    "/tmp/ray/session_2026-08-30_20-38-10_948658_3928917/logs/"
    "worker-dc109b0328084c3207600e2084d3ef3efd3cef855a6e4ae0a1da601a-01000000-3937346.out"
)
FLOAT = r"(?:np\.float64\()?([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)"
STEP_LINE = re.compile(r"^step:(\d+) - (.*)$", re.MULTILINE)
KEYS = {
    "reward": "critic/rewards/mean",
    "entropy": "actor/entropy",
    "pg_clipfrac": "actor/pg_clipfrac",
    "ppo_kl": "actor/ppo_kl",
    "response_mean": "response_length/mean",
    "response_clip_ratio": "response_length/clip_ratio",
    "actor_grad_norm": "actor/grad_norm",
    "vf_loss": "critic/vf_loss",
    "vf_clipfrac": "critic/vf_clipfrac",
    "vpred_mean": "critic/vpred_mean",
    "vf_explained_var": "critic/vf_explained_var",
    "critic_grad_norm": "critic/grad_norm",
    "step_time": "timing_s/step",
}


def get(payload, key):
    match = re.search(re.escape(key) + ":" + FLOAT, payload)
    return float(match.group(1)) if match else None


def parse(path):
    text = path.read_text(errors="ignore")
    rows, validations = [], []
    for match in STEP_LINE.finditer(text):
        step, payload = int(match.group(1)), match.group(2)
        if step > 0:
            row = {"step": step}
            row.update({name: get(payload, key) for name, key in KEYS.items()})
            if row["reward"] is not None:
                rows.append(row)
        validation = get(payload, "val-core/HuggingFaceH4/MATH-500/acc/mean@4")
        if validation is not None:
            validations.append({"step": step, "math500_mean_at_4": validation})
    return rows, validations


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style(ax, title, percent=False):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("Global step")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))


def line(ax, rows, key, color="#2a78d6", label_end=True):
    usable = [row for row in rows if row.get(key) is not None]
    ax.plot([row["step"] for row in usable], [row[key] for row in usable], color=color, linewidth=2)
    if usable and label_end:
        last = usable[-1]
        ax.annotate(f"{last[key]:.3g}", (last["step"], last[key]), xytext=(5, 3), textcoords="offset points", fontsize=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--output-dir", type=Path, default=Path(os.path.expandvars("${PROJECT_DIR}/results/analysis")))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, validations = parse(args.log)
    if not rows or not validations:
        raise RuntimeError("Could not parse PPO metrics and validation data")
    write_csv(args.output_dir / "ppo_metrics.csv", rows)
    write_csv(args.output_dir / "ppo_validation.csv", validations)

    blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))

    ax = axes[0, 0]
    ax.plot([r["step"] for r in validations], [r["math500_mean_at_4"] for r in validations], color=blue, linewidth=2, marker="o", markersize=5)
    last = validations[-1]
    ax.annotate(f"{last['math500_mean_at_4']:.1%}", (last["step"], last["math500_mean_at_4"]), xytext=(5, 3), textcoords="offset points", fontsize=8)
    style(ax, "MATH500 mean@4", percent=True)

    ax = axes[0, 1]
    line(ax, rows, "vf_loss", blue)
    style(ax, "Critic value loss")
    ax.set_yscale("log")

    ax = axes[0, 2]
    line(ax, rows, "vf_explained_var", blue)
    ax.axhline(0, color="#898781", linewidth=1)
    style(ax, "Critic explained variance")

    ax = axes[1, 0]
    line(ax, rows, "entropy", blue)
    style(ax, "Actor entropy")

    ax = axes[1, 1]
    line(ax, rows, "response_clip_ratio", blue, False)
    line(ax, rows, "pg_clipfrac", orange, False)
    ax.axhline(0.05, color="#898781", linewidth=1)
    ax.legend(["Response truncation", "Policy clip fraction", "5% threshold"], frameon=False, fontsize=8)
    style(ax, "Clipping and truncation", percent=True)

    ax = axes[1, 2]
    line(ax, rows, "reward", blue, False)
    line(ax, rows, "vpred_mean", aqua, False)
    ax.legend(["Training reward", "Critic prediction mean"], frameon=False, fontsize=8)
    style(ax, "Reward and critic prediction")

    completed = rows[-1]["step"]
    fig.suptitle(f"PPO training diagnostics — {completed}/100 steps", fontsize=16, fontweight="bold", y=0.99)
    fig.text(0.5, 0.015, "20k SFT · balanced L1–L4 curriculum · n=8 · 16k response cap · critic warmup=5", ha="center", fontsize=9, color="#52514e")
    fig.subplots_adjust(top=0.91, bottom=0.085, left=0.065, right=0.985, hspace=0.30, wspace=0.23)
    output = args.output_dir / "ppo_training_diagnostics"
    fig.savefig(output.with_suffix(".png"), dpi=180, facecolor="#fcfcfb")
    fig.savefig(output.with_suffix(".svg"), facecolor="#fcfcfb")
    print(f"Parsed {len(rows)} steps and {len(validations)} validation points; latest step={completed}")


if __name__ == "__main__":
    main()
