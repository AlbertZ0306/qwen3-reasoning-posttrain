#!/usr/bin/env python3
"""诊断打分器：把 prompt 原文、模型输出、ground_truth、score 并排打出来。

用途：pass@1 出现异常的 0%（且截断率也是 0）时，八成是打分口径和模型输出格式
对不上，而不是模型不会做。这个脚本用来分辨这两种情况。
"""
import os
import sys

sys.path.insert(0, os.path.expandvars("${PROJECT_DIR}/verl-v080"))

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from verl.utils.reward_score import default_compute_score

def main():
    MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars("${MODEL_DIR}/Qwen3-1.7B")
    PARQUET = sys.argv[2] if len(sys.argv) > 2 else os.path.expandvars("${DATA_DIR}/gsm8k/train.parquet")
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    t = pq.read_table(PARQUET)
    rows = []
    for i in range(K):
        rm = t.column("reward_model")[i].as_py()
        rows.append({
            "p": t.column("prompt")[i].as_py(),
            "gt": (rm if isinstance(rm, dict) else dict(rm))["ground_truth"],
            "ds": t.column("data_source")[i].as_py(),
        })

    print("=" * 70)
    print("data_source:", rows[0]["ds"])
    print("=== prompt 原文 ===")
    print(rows[0]["p"])
    print("=== ground_truth ===", repr(rows[0]["gt"]))

    tok = AutoTokenizer.from_pretrained(MODEL)
    kw = {}
    if "enable_thinking" in (getattr(tok, "chat_template", None) or ""):
        kw["enable_thinking"] = False
    texts = [tok.apply_chat_template(r["p"], tokenize=False, add_generation_prompt=True, **kw) for r in rows]
    print("\n=== 渲染后 prompt (前 500 字符) ===")
    print(texts[0][:500])

    llm = LLM(MODEL, gpu_memory_utilization=0.85, max_model_len=4096, seed=0)
    outs = llm.generate(texts, SamplingParams(n=1, temperature=1.0, max_tokens=1024))

    for r, o in zip(rows, outs):
        txt = o.outputs[0].text
        try:
            s = default_compute_score(r["ds"], txt, r["gt"])
        except Exception as e:
            s = f"EXC {e}"
        print("\n" + "=" * 70)
        print("=== 输出末尾 400 字符 ===")
        print("..." + txt[-400:])
        print(f">>> finish={o.outputs[0].finish_reason}  len={len(o.outputs[0].token_ids)}")
        print(f">>> gt={r['gt']!r}   score={s}")


if __name__ == "__main__":
    main()
