"""单轮长 CoT SFT dataset —— 绕开 MultiTurnSFTDataset 的逐轮拼接会丢 <think> 的问题。

## 为什么需要它

verl v0.8.0 的 `MultiTurnSFTDataset.__getitem__` 对**每条 message 单独**调
`apply_chat_template(messages=[message])` 再拼接。而 Qwen3 的模板只在
「最后一个 user 之后的 assistant」里保留 `<think>` 块；单条渲染时没有 user 参照，
推理过程会被整个剥掉。20k 数据实测：

    整体渲染          2914 tok   （含完整 <think>）
    assistant 单独渲染  589 tok   （<think> 被丢弃）

它自带的 `sanity_check` 会因此抛 AssertionError。**但 `ignore_input_ids_mismatch=True`
是错误的解法**——那等于接受拼接结果，用「没有推理过程的答案」做 SFT，
和长 CoT 冷启动的目的正好相反，且不报错，只会静默训出一个不会思考的模型。

## 做法

整体渲染一次拿 input_ids，loss_mask 用 prompt 前缀长度切：

    full = apply_chat_template(messages,     add_generation_prompt=False)
    pref = apply_chat_template(messages[:-1], add_generation_prompt=True, enable_thinking=True)
    loss_mask[:len(pref)] = 0    # prompt + "<|im_start|>assistant\n" 不计 loss
    loss_mask[len(pref):] = 1    # <think>...</think> + 答案 + <|im_end|> 计 loss

与父类的 loss 语义一致（父类也把 generation_prompt 段 mask 掉）。

`enable_thinking=True` 是刻意的：要和 RL 阶段采样时的模板一致。设 False 模板会注入
空的 `<think></think>`，与 SFT 教出的格式打架 —— E1a 同源的坑。

## 前提（已在 20k 全量上验证）

    prefix 性质 full[:len(pref)] == pref     20000/20000 成立
    整体渲染含 <think>                        20000/20000 成立

前缀性质在 __getitem__ 里仍然断言，数据换了会立刻暴露而不是静默错。

用法：
    data.custom_cls.path=${PROJECT_DIR}/scripts/sft_dataset_singleturn.py
    data.custom_cls.name=SingleTurnThinkSFTDataset
"""

import torch

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
from verl.utils.py_functional import convert_nested_value_to_list_recursive


class SingleTurnThinkSFTDataset(MultiTurnSFTDataset):
    """单轮 (user, assistant) 数据，整体渲染保留 <think>。

    复用父类的 __init__ / _download / _read_files_and_process，只重写 __getitem__。
    """

    def __getitem__(self, item):
        row_dict: dict = self.dataframe.iloc[item].to_dict()
        messages: list = convert_nested_value_to_list_recursive(row_dict[self.messages_key])

        assert len(messages) >= 2 and messages[-1]["role"] == "assistant", (
            f"期望单轮且最后一条是 assistant，实际角色序列: {[m['role'] for m in messages]}"
        )

        kwargs = {**self.apply_chat_template_kwargs}
        full = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=True, **kwargs
        )
        pref = self.tokenizer.apply_chat_template(
            messages[:-1], add_generation_prompt=True, tokenize=True, enable_thinking=True, **kwargs
        )

        # 前缀性质是 loss_mask 正确的前提，破了必须立刻炸而不是训出错东西
        assert list(full[: len(pref)]) == list(pref), (
            f"第 {item} 条的 prompt 渲染不是整体渲染的前缀，无法定位 assistant 起点。"
            f"prompt={len(pref)} full={len(full)}"
        )

        input_ids = torch.tensor(full, dtype=torch.long)
        loss_mask = torch.zeros_like(input_ids)
        loss_mask[len(pref) :] = 1
        attention_mask = torch.ones_like(input_ids)
        position_ids = torch.arange(input_ids.shape[0], dtype=torch.long)

        seq_len = input_ids.shape[0]
        if seq_len > self.max_length and self.truncation == "error":
            raise ValueError(f"{seq_len=} is larger than {self.max_length=}")

        if self.pad_mode == DatasetPadMode.NO_PADDING:
            if seq_len > self.max_length:
                input_ids = input_ids[: self.max_length]
                loss_mask = loss_mask[: self.max_length]
                position_ids = position_ids[: self.max_length]
            return {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "loss_mask": loss_mask,
            }
        elif self.pad_mode == DatasetPadMode.RIGHT:
            if seq_len < self.max_length:
                pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
                n = self.max_length - seq_len
                input_ids = torch.cat((input_ids, torch.full((n,), pad_id, dtype=input_ids.dtype)))
                attention_mask = torch.cat((attention_mask, torch.zeros((n,), dtype=attention_mask.dtype)))
                loss_mask = torch.cat((loss_mask, torch.zeros((n,), dtype=loss_mask.dtype)))
                position_ids = torch.cat((position_ids, torch.zeros((n,), dtype=position_ids.dtype)))
            elif seq_len > self.max_length:
                # truncation == "error" 已在上面拦掉
                sl = slice(-self.max_length, None) if self.truncation == "left" else slice(0, self.max_length)
                input_ids, attention_mask = input_ids[sl], attention_mask[sl]
                loss_mask, position_ids = loss_mask[sl], position_ids[sl]
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "loss_mask": loss_mask,
            }
        raise ValueError(f"Unknown pad mode {self.pad_mode}")
