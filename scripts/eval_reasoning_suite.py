#!/usr/bin/env python3
"""Evaluate Qwen3 checkpoints on a fixed math/science reasoning suite.

The script is intentionally worker-oriented: one process owns one GPU/model and
runs one benchmark at a time. Results are appended per prompt so --resume can
recover completed work after a timeout or worker failure.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DATASET_REVISIONS = {
    "aime24": ("math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103"),
    "aime25": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b"),
    "amc23": ("math-ai/amc23", "80815d37005feb82cd7f8fbc6901d5d3eff43057"),
    "minervamath": ("math-ai/minervamath", "ee46ddc498933b1977577953250ca5c66be64f96"),
    "olympiadbench": ("math-ai/olympiadbench", "4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84"),
    "beyondaime": ("ByteDance-Seed/BeyondAIME", "c705198ae1043810b1e1693bd879250b51a7a523"),
    "hmmt25": ("MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1"),
    "brumo25": ("MathArena/brumo_2025", "6de9bc0987f5710c6376ee980e1483dbeb55cfda"),
    "scibench": ("xw27/scibench", "93931252bc1b71d495e67390235940643d926958"),
    "mmlupro_stem": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
}

DATASET_DEFAULTS = {
    "aime24": (8, 16384),
    "aime25": (8, 16384),
    "amc23": (8, 8192),
    "beyondaime": (8, 16384),
    "hmmt25": (8, 16384),
    "brumo25": (8, 16384),
    "minervamath": (4, 8192),
    "olympiadbench": (4, 12288),
    "scibench": (1, 8192),
    "mmlupro_stem": (1, 4096),
}

MMLU_STEM = ("math", "physics", "chemistry", "engineering", "biology", "computer science", "health")
MATH_INSTRUCTION = (
    "Solve the problem step by step. Put only the final answer inside \\boxed{} at the end."
)
CHOICES = "ABCDEFGHIJ"


@dataclass
class Record:
    id: str
    dataset: str
    group: str
    question: str
    answer: object
    scorer: str
    metadata: dict


def normalize_unicode(text):
    return str(text).replace("−", "-").replace("–", "-").strip()


def prompt_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_key(record):
    return f"{record.dataset}:{record.id}"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_hf(name, split):
    from datasets import load_dataset

    repo, revision = DATASET_REVISIONS[name]
    return load_dataset(repo, revision=revision, split=split)


def math_record(dataset, idx, question, answer, **metadata):
    return Record(
        id=str(idx),
        dataset=dataset,
        group=str(metadata.get("group", "all")),
        question=str(question).strip(),
        answer=answer,
        scorer="math",
        metadata=metadata,
    )


def load_records(name, per_subject=100, limit=0):
    rows = []
    if name == "aime24":
        for row in load_hf(name, "test"):
            rows.append(math_record(name, row["id"], row["problem"], row["solution"]))
    elif name == "aime25":
        for row in load_hf(name, "test"):
            rows.append(math_record(name, row["id"], row["problem"], row["answer"]))
    elif name == "amc23":
        for row in load_hf(name, "test"):
            rows.append(math_record(name, row["id"], row["question"], row["answer"]))
    elif name == "minervamath":
        for idx, row in enumerate(load_hf(name, "test")):
            rows.append(math_record(name, idx, row["question"], row["answer"]))
    elif name == "beyondaime":
        for idx, row in enumerate(load_hf(name, "test")):
            rows.append(math_record(name, idx, row["problem"], row["answer"]))
    elif name in ("hmmt25", "brumo25"):
        for row in load_hf(name, "train"):
            rows.append(
                math_record(
                    name,
                    row["problem_idx"],
                    row["problem"],
                    row["answer"],
                    group=", ".join(row["problem_type"]),
                )
            )
    elif name == "olympiadbench":
        for row in load_hf(name, "test"):
            if row["subject"] != "Math" or row["language"] != "English" or row["modality"] != "Text-only":
                continue
            rows.append(
                math_record(
                    name,
                    row["id"],
                    row["question"],
                    row["final_answer"],
                    group=row["subfield"],
                    subfield=row["subfield"],
                    answer_type=row["answer_type"],
                    multiple_answer=bool(row["is_multiple_answer"]),
                )
            )
    elif name == "scibench":
        for idx, row in enumerate(load_hf(name, "train")):
            # problemid is not unique in the public release; preserve source row index.
            rid = f"{idx:04d}:{str(row['problemid']).strip()}"
            rows.append(
                Record(
                    id=rid,
                    dataset=name,
                    group=str(row["source"]).strip(),
                    question=str(row["problem_text"]).strip(),
                    answer=normalize_unicode(row["answer_number"]),
                    scorer="scibench",
                    metadata={
                        "source": str(row["source"]).strip(),
                        "problemid": str(row["problemid"]).strip(),
                        "unit": str(row["unit"]).strip(),
                        "answer_latex": str(row["answer_latex"]).strip(),
                    },
                )
            )
    elif name == "mmlupro_stem":
        by_category = {category: [] for category in MMLU_STEM}
        for row in load_hf(name, "test"):
            if row["category"] in by_category:
                by_category[row["category"]].append(row)
        rng = random.Random(0)
        selected = []
        for category in MMLU_STEM:
            category_rows = sorted(by_category[category], key=lambda row: str(row["question_id"]))
            rng.shuffle(category_rows)
            selected.extend(category_rows[:per_subject])
        for row in selected:
            options = [option for option in row["options"] if option != "N/A"]
            rows.append(
                Record(
                    id=str(row["question_id"]),
                    dataset=name,
                    group=row["category"],
                    question=row["question"],
                    answer=row["answer"],
                    scorer="mcq",
                    metadata={"category": row["category"], "options": options, "source": row["src"]},
                )
            )
    else:
        raise ValueError(f"Unknown dataset: {name}")

    if limit:
        rows = rows[:limit]
    if len({stable_key(row) for row in rows}) != len(rows):
        raise ValueError(f"{name}: record IDs are not unique")
    return rows


def render_user_prompt(record):
    if record.scorer == "mcq":
        options = "\n".join(f"{CHOICES[i]}. {option}" for i, option in enumerate(record.metadata["options"]))
        return (
            "The following is a multiple choice question about "
            f"{record.group}. Think step by step and finish with exactly "
            '"the answer is (X)", where X is the correct letter.\n\n'
            f"Question:\n{record.question}\nOptions:\n{options}\nAnswer: Let's think step by step."
        )
    if record.scorer == "scibench":
        unit = record.metadata.get("unit") or "dimensionless"
        return (
            f"{record.question}\n\nThe required answer unit is: {unit}. "
            f"{MATH_INSTRUCTION}"
        )
    return f"{record.question}\n\n{MATH_INSTRUCTION}"


def build_text(record, tokenizer, enable_thinking):
    messages = [{"role": "user", "content": render_user_prompt(record)}]
    kwargs = {}
    if "enable_thinking" in (getattr(tokenizer, "chat_template", None) or ""):
        kwargs["enable_thinking"] = enable_thinking
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def clean_gold(value):
    value = normalize_unicode(value)
    if value.startswith("\\boxed{") and value.endswith("}"):
        return value[7:-1]
    if value.startswith("$") and value.endswith("$"):
        return value[1:-1]
    return value


def normalize_golds(record):
    answer = record.answer
    if isinstance(answer, list):
        values = [clean_gold(value) for value in answer]
        # Multiple-answer rows encode all required answers as list elements. A
        # single boxed set/tuple gives math-verify a deterministic all-or-nothing comparison.
        if record.metadata.get("multiple_answer") and len(values) > 1:
            return [", ".join(values)]
        return values
    return [clean_gold(answer)]


def extract_math_target(output):
    output = re.sub(r"(?s)<think>.*?</think>", "", output)
    boxed = last_boxed(output)
    if boxed is not None:
        return f"\\boxed{{{boxed}}}", True
    anchors = list(
        re.finditer(
            r"(?is)(?:final answer|the answer is|therefore[, ]+the answer is)\s*[:=]?\s*([^\n]+)",
            output,
        )
    )
    if anchors:
        return anchors[-1].group(1).strip(), False
    return None, False


def score_math(output, record):
    from math_verify import parse, verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    target, strict_format = extract_math_target(output)
    if target is None:
        return {"correct": False, "strict_correct": False, "extracted": None, "error": "extract"}
    pred = parse(
        target,
        (LatexExtractionConfig(), ExprExtractionConfig()),
        fallback_mode="first_match",
        extraction_mode="any_match",
        parsing_timeout=5,
    )
    if not pred:
        return {"correct": False, "strict_correct": False, "extracted": None, "error": "extract"}

    parse_errors = []
    for gold_text in normalize_golds(record):
        boxed = f"\\boxed{{{gold_text}}}"
        try:
            gold = parse(
                boxed,
                (LatexExtractionConfig(), ExprExtractionConfig()),
                fallback_mode="first_match",
                extraction_mode="any_match",
                parsing_timeout=5,
            )
            if gold and verify(gold, pred, strict=True, timeout_seconds=5):
                return {
                    "correct": True,
                    "strict_correct": strict_format,
                    "extracted": [str(value) for value in pred],
                    "error": None,
                }
        except Exception as exc:
            parse_errors.append(type(exc).__name__)
    return {
        "correct": False,
        "strict_correct": False,
        "extracted": [str(value) for value in pred],
        "error": "verify:" + ",".join(parse_errors) if parse_errors else None,
    }


def last_boxed(text):
    starts = [match.start() for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        return None
    start = starts[-1]
    brace = text.find("{", start)
    depth = 0
    for idx in range(brace, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : idx]
    return None


def parse_numeric(text):
    text = normalize_unicode(text).replace(",", "")
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    scientific = re.search(
        rf"({number})\s*(?:\\+times|\\+cdot|[xX*])\s*10\s*\^\s*\{{?\s*([+-]?\d+)\s*\}}?",
        text,
    )
    if scientific:
        return float(scientific.group(1)) * 10 ** int(scientific.group(2))
    power = re.search(rf"10\s*\^\s*\{{?\s*([+-]?\d+)\s*\}}?", text)
    if power:
        return 10.0 ** int(power.group(1))
    match = re.search(rf"{number}(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else None


def parse_numeric_expression(text):
    """Parse a final numeric answer, including LaTeX fractions and constants."""
    from math_verify import parse
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    boxed = f"\\boxed{{{text}}}"
    try:
        values = parse(
            boxed,
            (LatexExtractionConfig(), ExprExtractionConfig()),
            fallback_mode="first_match",
            extraction_mode="any_match",
            parsing_timeout=5,
        )
        for value in values:
            if isinstance(value, str):
                continue
            numeric = complex(value.evalf())
            if abs(numeric.imag) < 1e-12:
                return float(numeric.real)
    except Exception:
        pass
    return parse_numeric(text)


def extract_final_numeric(text):
    text = re.sub(r"(?s)<think>.*?</think>", "", text)
    boxed = last_boxed(text)
    if boxed is not None:
        value = parse_numeric_expression(boxed)
        if value is not None:
            return value, boxed
    anchors = list(
        re.finditer(
            r"(?is)(?:final answer|the answer is|therefore[, ]+the answer is)\s*[:=]?\s*([^\n]+)",
            text,
        )
    )
    if anchors:
        value = parse_numeric_expression(anchors[-1].group(1))
        if value is not None:
            return value, anchors[-1].group(1).strip()
    return None, None


def score_scibench(output, record):
    pred, extracted = extract_final_numeric(output)
    if pred is None:
        return {"correct": False, "strict_correct": False, "extracted": None, "error": "extract"}
    gold = parse_numeric_expression(str(record.answer))
    if gold is None:
        return {"correct": False, "strict_correct": False, "extracted": extracted, "error": "gold"}
    correct = math.isclose(pred, gold, rel_tol=0.05, abs_tol=1e-8)
    strict = math.isclose(pred, gold, rel_tol=1e-4, abs_tol=1e-8)
    return {"correct": correct, "strict_correct": strict, "extracted": extracted, "error": None}


def extract_mcq(text):
    text = re.sub(r"(?s)<think>.*?</think>", "", text)
    patterns = (
        r"(?i)the\s+(?:final\s+)?answer\s+is\s*\(?\s*([A-J])\s*\)?",
        r"(?i)final\s+answer\s*[:=]\s*\(?\s*([A-J])\s*\)?",
        r"(?i)\\boxed\s*\{\s*([A-J])\s*\}",
    )
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            return matches[-1].upper()
    matches = re.findall(r"\b([A-J])\b", text.upper())
    return matches[-1] if matches else None


def score_mcq(output, record):
    pred = extract_mcq(output)
    return {
        "correct": pred == record.answer,
        "strict_correct": pred == record.answer,
        "extracted": pred,
        "error": None if pred else "extract",
    }


def score_output(output, record):
    try:
        if record.scorer == "math":
            return score_math(output, record)
        if record.scorer == "scibench":
            return score_scibench(output, record)
        if record.scorer == "mcq":
            return score_mcq(output, record)
    except Exception as exc:
        return {"correct": False, "strict_correct": False, "extracted": None, "error": type(exc).__name__}
    raise ValueError(record.scorer)


def record_manifest(records, dataset):
    repo, revision = DATASET_REVISIONS[dataset]
    return {
        "dataset": dataset,
        "repository": repo,
        "revision": revision,
        "n_prompts": len(records),
        "records": [
            {
                "id": record.id,
                "group": record.group,
                "scorer": record.scorer,
                "prompt_sha256": prompt_hash(record.question),
            }
            for record in records
        ],
    }


def read_completed(path):
    completed = {}
    if not path.exists():
        return completed
    with path.open(errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                completed[row["key"]] = row
            except json.JSONDecodeError:
                print(f"[warn] ignoring partial JSONL line {line_no}: {path}", flush=True)
    return completed


def parse_deadline(value):
    if not value:
        return None
    if value.isdigit():
        return float(value)
    return datetime.fromisoformat(value).timestamp()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--dataset", choices=DATASET_REVISIONS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--n", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--gpu-mem", type=float, default=0.85)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--per-subject", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--deadline", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()

    default_n, default_max = DATASET_DEFAULTS[args.dataset]
    args.n = args.n or default_n
    args.max_tokens = args.max_tokens or default_max
    shard_index, num_shards = (int(value) for value in args.shard.split("/"))
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard {args.shard}")

    records = load_records(args.dataset, args.per_subject, args.limit)
    manifest = record_manifest(records, args.dataset)
    if args.manifest:
        atomic_json(args.manifest, manifest)
    if args.data_only:
        print(json.dumps({key: value for key, value in manifest.items() if key != "records"}, indent=2))
        return

    records = [record for index, record in enumerate(records) if index % num_shards == shard_index]
    completed = read_completed(args.out) if args.resume else {}
    records = [record for record in records if stable_key(record) not in completed]
    print(
        f"[{args.model_name}/{args.dataset}] shard={args.shard} pending={len(records)} "
        f"n={args.n} max_tokens={args.max_tokens}",
        flush=True,
    )
    if not records:
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=max(4096, args.max_tokens + 2048),
        trust_remote_code=True,
        seed=0,
    )
    sampling = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=0,
    )
    deadline = parse_deadline(args.deadline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    with args.out.open(mode, buffering=1) as handle:
        for offset in range(0, len(records), args.batch_size):
            if deadline and time.time() >= deadline:
                print(f"[deadline] {args.model_name}/{args.dataset}: saved {offset}/{len(records)} pending rows", flush=True)
                break
            batch = records[offset : offset + args.batch_size]
            texts = [build_text(record, tokenizer, args.enable_thinking) for record in batch]
            outputs = llm.generate(texts, sampling, use_tqdm=False)
            for record, output in zip(batch, outputs):
                samples = []
                for candidate in output.outputs:
                    score = score_output(candidate.text, record)
                    samples.append(
                        {
                            "text": candidate.text,
                            "extracted": score["extracted"],
                            "correct": bool(score["correct"]),
                            "strict_correct": bool(score["strict_correct"]),
                            "score_error": score["error"],
                            "finish_reason": candidate.finish_reason,
                            "n_tokens": len(candidate.token_ids),
                        }
                    )
                row = {
                    "key": stable_key(record),
                    "model": args.model_name,
                    "dataset": record.dataset,
                    "id": record.id,
                    "group": record.group,
                    "scorer": record.scorer,
                    "prompt_sha256": prompt_hash(record.question),
                    "answer": record.answer,
                    "metadata": record.metadata,
                    "protocol": {
                        "n": args.n,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "max_tokens": args.max_tokens,
                        "enable_thinking": args.enable_thinking,
                        "seed": 0,
                    },
                    "samples": samples,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done = min(offset + len(batch), len(records))
            print(f"[{args.model_name}/{args.dataset}] {done}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
