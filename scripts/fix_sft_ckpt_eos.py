"""修正 Base→SFT 产出的 ckpt 的 eos 配置。

## 问题

Qwen3-1.7B-Base 的对话 eos 是 `<|im_end|>`(151645)，但它的配置里写的是
`<|endoftext|>`(151643)——Base 模型本来就不做对话，这个默认值对它自己是对的。
SFT 后 ckpt 原样继承，于是：

    generation_config.json  eos_token_id = 151643      -> vLLM 不在 <|im_end|> 停
    tokenizer_config.json   eos_token    = <|endoftext|> -> verl 算 response 长度用错 token

实测（scripts/diag_eos.py，MATH500 16 题）：

    默认            长度 p50 = 8192   达上限 12/16   finish_reason = length
    stop=[151645]   长度 p50 = 2470   达上限  1/16   finish_reason = stop

模型**正确发出了 <|im_end|>**（14/16 的文本里有），只是没人认它。p50=2470 与 SFT
训练数据的 p50=2574 吻合，说明 SFT 本身是好的，纯粹是配置问题。

影响面：pass rate 评测虚高截断率、生成慢 3 倍；RL 阶段每条 rollout 跑满
max_response_length，reward 被「能否写完」主导 —— E1a 同源的坑。

## 做法

对齐 Qwen3-1.7B-Instruct 的官方配置：

    generation_config.json  eos_token_id = [151645, 151643]   # im_end 优先，endoftext 兜底
    tokenizer_config.json   eos_token    = "<|im_end|>"

保留 151643 是因为 Base 词表里它仍是合法终止符，留着不会有害。

用法：
    python scripts/fix_sft_ckpt_eos.py ${CKPT_DIR}/s1_sft_*/global_step_*/huggingface
"""

import json
import shutil
import sys
from pathlib import Path

IM_END = 151645
ENDOFTEXT = 151643


def patch(d: Path) -> bool:
    changed = False

    gc = d / "generation_config.json"
    if gc.exists():
        cfg = json.loads(gc.read_text())
        if cfg.get("eos_token_id") != [IM_END, ENDOFTEXT]:
            if not (gc.parent / "generation_config.json.bak").exists():
                shutil.copy(gc, gc.with_suffix(".json.bak"))
            cfg["eos_token_id"] = [IM_END, ENDOFTEXT]
            cfg["pad_token_id"] = ENDOFTEXT
            cfg.pop("max_new_tokens", None)  # 2048 会悄悄截断，交给调用方指定
            gc.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
            changed = True

    tc = d / "tokenizer_config.json"
    if tc.exists():
        cfg = json.loads(tc.read_text())
        if cfg.get("eos_token") != "<|im_end|>":
            if not (tc.parent / "tokenizer_config.json.bak").exists():
                shutil.copy(tc, tc.with_suffix(".json.bak"))
            cfg["eos_token"] = "<|im_end|>"
            tc.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
            changed = True

    return changed


def main():
    dirs = [Path(p) for p in sys.argv[1:]]
    if not dirs:
        print(__doc__)
        sys.exit(1)
    for d in dirs:
        if not (d / "config.json").exists():
            print(f"[skip] {d} 不像 HF 模型目录")
            continue
        print(f"{'[已修改]' if patch(d) else '[无需改]'} {d}")
        gc = json.loads((d / "generation_config.json").read_text())
        tc = json.loads((d / "tokenizer_config.json").read_text())
        print(f"          eos_token_id={gc.get('eos_token_id')}  eos_token={tc.get('eos_token')!r}")


if __name__ == "__main__":
    main()
