"""诊断：SFT ckpt 是否因 generation_config 的 eos 缺 <|im_end|> 而停不下来。

Qwen3-1.7B-Base 的 generation_config.json 只有 eos_token_id=151643 (<|endoftext|>)，
而对话格式以 <|im_end|>(151645) 结尾。SFT 产出的 ckpt 原样继承了这个配置，
于是 vLLM 永远等不到 eos，一路生成到 max_tokens。

对照 A（默认）vs B（显式 stop_token_ids=[151645]）即可判定：
若 B 的长度分布回落到 SFT 训练分布（p50≈2600），说明模型本身正常，是配置问题。

必须 __main__ guard：vLLM 用 spawn。
"""

import os
import sys

sys.path.insert(0, os.path.expandvars("${PROJECT_DIR}/verl-v080"))

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

IM_END = 151645


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars("${CKPT_DIR}/s1_sft_5k_v2/global_step_156/huggingface")
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 12288

    tok = AutoTokenizer.from_pretrained(model)
    t = pq.read_table(os.path.expandvars("${DATA_DIR}/math500/test.parquet"))
    texts = [
        tok.apply_chat_template(
            t.column("prompt")[i].as_py(), tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        for i in range(k)
    ]

    llm = LLM(model, tensor_parallel_size=1, gpu_memory_utilization=0.85, max_model_len=max_tokens + 1024, seed=0)

    def run(tag, **extra):
        outs = llm.generate(texts, SamplingParams(n=1, temperature=1.0, max_tokens=max_tokens, **extra))
        lens = sorted(len(o.outputs[0].token_ids) for o in outs)
        n_cap = sum(1 for x in lens if x >= max_tokens)
        has_end = sum("<|im_end|>" in tok.decode(o.outputs[0].token_ids) for o in outs)
        print(f"\n=== {tag} ===")
        print(f"  长度 p50={lens[len(lens) // 2]}  min={lens[0]}  max={lens[-1]}")
        print(f"  达 {max_tokens} 上限: {n_cap}/{len(lens)}")
        print(f"  文本中出现 <|im_end|>: {has_end}/{len(lens)}")
        print(f"  finish_reason: {[o.outputs[0].finish_reason for o in outs][:8]}")
        return outs, lens

    _, la = run("A 默认（eos=151643 only）")
    outs_b, lb = run("B 显式 stop_token_ids=[151645]", stop_token_ids=[IM_END])

    print(f"\n>>> p50: {la[len(la) // 2]} -> {lb[len(lb) // 2]}")
    print(">>> B 的一条输出尾部 300 字符:")
    print(repr(tok.decode(outs_b[0].outputs[0].token_ids)[-300:]))


if __name__ == "__main__":
    main()
