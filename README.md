# Qwen3-1.7B 推理后训练：Base → SFT 冷启动 → 课程 RL（GRPO / PPO / DAPO 对照）

个人项目（2026-08 至 2026-09，约 4 周）。在单机 8 卡、卡间只有 PCIe 的条件下，从 **Qwen3-1.7B-Base** 出发，完整跑通 **SFT 冷启动 → 课程 RL → 11 项推理基准统一评测**，并在同一起点、同一数据、同一预算下对照 **GRPO、PPO（GAE）、DAPO** 三种算法。

> 本仓库是实验工程的公开整理版，内容包括脚本、实验文档和结果汇总。原始训练日志、checkpoint 和数据集没有放进来；服务器上的绝对路径统一替换成了 `${PROJECT_DIR}` / `${DATA_DIR}` 等变量，详见 [复现说明](#复现说明)。

## 结果

统一离线评测：thinking 模式，T = 1.0，每题采样 8 次，指标为 avg@8。

| 模型 | MATH500 | AIME24 | AIME25 | 11 项宏平均 | 去掉 MATH500 的 10 项 |
|---|---|---|---|---|---|
| SFT-20k（RL 起点） | 53.5 | 1.67 | 3.75 | 17.88 | 14.32 |
| **GRPO-100** | **69.0** | **9.17** | **11.25** | **25.88** | **21.57** |
| PPO-100 | 67.1 | 7.08 | 10.00 | 24.78 | 20.55 |
| DAPO-100 | 57.9 | 4.58 | 3.33 | 20.05 | 16.27 |

- GRPO 在 11 项中拿到 8 项第一；PPO 在 MMLU-Pro STEM 上最高（47.14）；DAPO 截断最少，但涨幅最小。
- 除 MATH500 外的 10 项都没有参与训练和选模。数学 RL 也带动了 OlympiadBench、SciBench、MMLU-Pro STEM 的提升，没有观察到 STEM 能力退化。
- 完整结果见 `results/reasoning_suite_20260901/summary/`（`comparison.csv`、`all_results.json`）。

## 方法与关键发现

### 1. 训练前标定：先用小成本测清楚，再投入长时间训练（`docs/PASS_RATE_METHODOLOGY.md`）
- **选题看 eff@n，不看 pass@1。** eff@n 是同一道题采样 n 次时“有对有错”的题目占比。GRPO 只有这类组的优势非零，全对或全错的组没有梯度。实现上只采一次 n=16，再按超几何分布精确换算 eff@4 / 8 / 16（`scripts/measure_pass_rate.py`）。
- **双口径打分。** strict 口径等于 RL 实际拿到的 reward，lenient 口径代表能力上限，两者之差就是格式损失。例如 GSM8K 上 lenient 75.3%、strict 只有 1.5%：直接拿它做冒烟测试，会出现“跑通了但什么也没学到”的假成功。
- **数据检查。** 发现 dapo-math-17k 实际是 17,398 道题、每道重复 103 次。
- **路线决策。** mini-batch 扫描显示 instruct 起点的 clipfrac 只有约 0.1%。ratio≈1 时，PPO-clip、GSPO、CISPO 都近似退化为 REINFORCE，无法区分。同时，MATH L5 上 Base 只有 2.5%（instruct 为 44.5%），提升空间大得多。因此改走 Base → SFT → RL。

### 2. SFT 冷启动（`scripts/prepare_sft_data.py`、`scripts/sft_dataset_singleturn.py`）
- **数据**：OpenR1-Math-220k 的 default 子集（已经过 Math-Verify 校验），共 93,733 条。
  - 过滤：去掉长度超限和退化样本（缺 `\boxed{}`、重复行、重复 20-gram）；
  - 抽样：嵌套抽样 1k ⊂ 5k ⊂ 20k，其中 20k 档约 51.1M token。
- **修过的问题**：
  1. **`<think>` 被静默剥离**：verl 的多轮 SFT 数据集逐条渲染 message，会把 `<think>` 去掉。以 20k 数据实测，整体渲染为 2914 token，逐条渲染只剩 589 token。改为自写数据集，整体渲染一次，只对 assistant 部分计算 loss。
  2. **EOS 配置**：Base 模型的 EOS 只有 `<|endoftext|>`，推理时遇到 `<|im_end|>` 不会停，输出长度 p50 达到 8192。修正后 p50 为 2470，和 SFT 数据的 p50（2574）吻合（`scripts/fix_sft_ckpt_eos.py`）。
  3. **数据量下限**：1k 档的截断率仍有 69–75%，说明这个数据量不足以学会长 CoT 的终止格式。

### 3. 课程 RL
- **为什么做课程**：SFT 后用长度探针（n=8，16k 上限）测得 MATH L5 截断率 24–27%，于是只训练 L1–L4，四档各 1280 题、分层配额采样。
- **L5 准入门槛**：截断 <5%、pass@1 在 10–85% 之间、eff@n 有非退化信号，满足后按 10% 配额逐步加入。
- **共同配置**：thinking 模式，n=8，16k 上限，batch 128 / mini-batch 32，lr 1e-6，FSDP2 训练 + vLLM rollout（TP=1）。三种算法各训练 100 步，训练期截断率保持在 0.5%–5.3%。
- **PPO 诊断**：critic 随机初始化时，首步 explained variance 为 −9.2，vf_clipfrac 达 50–84%，优势估计基本是噪声。改用 critic warmup 加独立的 critic 学习率（1e-5）后，explained variance 回升到 0.59（`results/analysis/ppo_training_diagnostics.png`）。
- **熵的变化**：GRPO 从 0.565 降到 0.145；PPO 降到 0.074，有坍塌风险；DAPO 维持在约 0.9–1.1，但涨幅最小（`results/analysis/grpo_dapo_comparison.png`）。

### 4. 评测工程（`scripts/eval_reasoning_suite.py`、`scripts/merge_reasoning_suite.py`）
- **统一协议**：固定数据集 revision、ID 和 hash；按 prompt 追加写入，支持断点续跑；完整性门禁要求 40 / 40 单元齐全，missing、dup、parse error 均为 0。
- **答案抽取修正**：原抽取器会把 Qwen3 生成的第二个未闭合 `<think>` 误判为抽取失败。用确定性 scorer 重评后，4418 个失败样本中有 1096 个解析成功，其中 75 个恢复为正确。

## 局限

- 每种算法只跑了 **1 个 seed**。GRPO 和 PPO 宏平均只差 1.1 个点，不足以下“哪个算法更好”的结论；SFT → RL 的提升（MATH500 +15.5）则远大于起点噪声。
- AIME 每年只有 30 题，置信区间很宽，例如 GRPO 在 AIME25 上的 95% CI 为 3.3–20.8%。
- 长题截断会污染绝对分数，例如 OlympiadBench 截断率 GRPO 20.7%、PPO 30.4%、DAPO 1.8%。
- DAPO 这一组同时改了多个变量：动态过滤、clip 0.2 / 0.28、去掉 KL、token-mean。它不是单变量消融，而且 clipfrac 仍约 0.1%，clip-higher 实际没有起作用。
- 还没做：多 seed 复核、L5 升阶、冷启动数据量对 RL 涨幅的影响。

## 目录

```
scripts/   数据准备、pass rate 标定、SFT、课程 RL（r1–r4）、评测与作图脚本
docs/      实验日志 EXPERIMENT_LOG、标定方法 PASS_RATE_METHODOLOGY、路线 BASE_SFT_ROADMAP、指标解读 RL_METRICS_GUIDE
results/   pass rate 矩阵、长度探针、训练曲线汇总（csv / png）、统一评测结果
```

## 复现说明

- **框架**：[verl](https://github.com/verl-project/verl)，使用上游 @2781c1e4 和 v0.8.0，未做修改；vLLM 0.11；flash-attn 2.8.1。
- **硬件**：8 × RTX PRO 5000 Blackwell 72GB（sm_120），没有 NVLink，所以训练用 FSDP2，rollout 用 TP=1，多卡一律数据并行。
- **路径**：脚本通过 `scripts/_common_env.sh` 读取 `WORK_DIR`、`PROJECT_DIR`、`DATA_DIR`、`MODEL_DIR`、`CKPT_DIR`、`CONDA_DIR` 等环境变量，运行前按自己的环境设置。
- **运行顺序**：
  1. `run_pass_rate_matrix.sh`：标定；
  2. `prepare_sft_data.py` → `s1_sft_coldstart.sh` → `fix_sft_ckpt_eos.py`：SFT 冷启动；
  3. `r1_curriculum_probe.sh` → `r2_*` / `r3_*` / `r4_*`：课程 RL；
  4. `eval_reasoning_suite.py` → `merge_reasoning_suite.py`：评测。

## 许可证

本仓库的脚本和文档以 [MIT](LICENSE) 许可证发布。依赖的 verl 为上游 Apache-2.0 项目，本仓库不包含其代码。
