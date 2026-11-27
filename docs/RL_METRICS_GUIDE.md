# RL 后训练指标指南与 GRPO / DAPO 对比

> 数据：R2 GRPO 与 R4 DAPO，均从 20k v2 SFT 起点、L1-L4 平衡课程池、n=8、16k response 上限训练 100 步。
> 图表：`results/analysis/grpo_dapo_comparison.png`；逐步数据：`results/analysis/grpo_dapo_metrics.csv`。

## 一、指标优先级

### A. 必须首先关注：固定验证集能力

| 指标 | 含义 | 健康信号 | 风险信号 |
|---|---|---|---|
| `val ... acc/mean@n` | 固定验证题每题采样 n 次的平均正确率，是主效果指标 | 多个验证点持续上升 | train reward 上升但 val 不升或下降 |
| `best@n` / `pass@n` | n 次采样至少一次答对的能力上限/探索覆盖 | 与 mean@n 同升 | best@n 高、mean@n 低：模型偶尔会做但不稳定 |
| 分难度准确率 | L1-L5 各自的学习效果 | 主训练难度与泛化难度都提升 | 简单题提升、难题退化或被长度截断 |

不要用单个验证点排名算法。固定题集、相同采样参数、相同 seed；同时看最终点、峰值、曲线 AUC 和至少两个 seed。

### B. Reward 与有效学习信号

| 指标 | 含义 | 注意 |
|---|---|---|
| `critic/score/mean` / `critic/rewards/mean` | 当前训练 batch 的原始任务 reward；当前规则奖励下二者基本相同 | batch 每步不同，噪声大，不能替代固定验证集 |
| `advantages/mean/max/min` | 策略梯度的相对学习信号 | GRPO/DAPO 中应有正有负；全零表示 group 全对/全错或打分退化 |
| `all_fail` / `all_pass` / `eff@n` | 有多少 prompt 能产生非零组内 advantage | 动态过滤关注的核心；需按难度记录 |

### C. 长度与终止行为

| 指标 | 含义 | 本项目门槛 |
|---|---|---|
| `response_length/mean` | rollout 平均输出 token 数 | 结合能力判断；单独下降不一定是好事 |
| `response_length/max` | 最长响应；通常等于上限 | 出现少量等于上限正常 |
| `response_length/clip_ratio` | 因达到 `max_response_length` 被截断的比例 | `<5%` 健康，`5-10%` 警告，`>10%` 结果受污染 |
| `response/aborted_ratio` | rollout 异常中止比例 | 应接近 0 |

长度必须与 reward、val 联合解释。变短且验证提升通常是推理更高效；变短但验证下降可能是模式坍缩或过早终止。

### D. 策略分布与稳定性

| 指标 | 含义 | 风险信号 |
|---|---|---|
| `actor/entropy` | token 分布的不确定性/探索度 | 快速趋近 0：策略坍缩；持续升高且 val 不升：策略过散 |
| `actor/ppo_kl` | 本次更新前后策略的近似 KL | 突然高几个数量级：更新失稳 |
| `actor/pg_clipfrac` | token 中 importance ratio 越过 PPO clip 区间的比例 | 太高表示更新过猛；很低表示 clipping 几乎没参与 |
| `actor/grad_norm` | actor 梯度范数 | 尖峰、持续增长或 NaN 表示不稳定 |
| `actor/kl_loss` | 对 reference 策略的 KL 约束损失 | 只在 `use_kl_loss=True` 时存在；持续增长说明逐渐偏离参考模型 |

`pg_clipfrac` 低不等于没有学习。本项目 GRPO 在约 0.1% clipfrac 下仍将 MATH500 提升约 16 个百分点；它只说明 clip 家族的差异很难被激活。

### E. PPO critic 专属指标

| 指标 | 含义 | 健康信号 |
|---|---|---|
| `critic/vf_loss` | value prediction loss | warmup 后下降并稳定 |
| `critic/vpred_mean` | critic 预测的平均 return | 应逐渐接近实际 return/reward 尺度 |
| `critic/vf_explained_var` | value 对 return 方差的解释比例；1 最好，0 无解释，负值比常数预测更差 | 从负值向 0/正值回升 |
| `critic/vf_clipfrac` | value 更新被裁剪的比例 | 初期可高，随后应下降 |
| `critic/grad_norm` | critic 梯度范数 | 不应持续数百或爆炸 |

本项目 PPO 首步 `vf_explained_var=-26.47`、`vf_clipfrac=83.8%`、`grad_norm=864`，说明 critic 尚未建立，不能直接扩到 100 步；需 critic warmup / 更小 critic lr 后重测。

### F. 性能与工程指标

| 指标 | 含义 | 用途 |
|---|---|---|
| `timing_s/gen` | rollout 生成耗时 | 长 thinking 模式的主瓶颈 |
| `timing_s/old_log_prob`, `ref`, `values` | actor/ref/critic 前向耗时 | 判断 PPO、KL 的额外成本 |
| `timing_s/update_actor`, `update_critic` | 反向更新耗时 | 调 token micro-batch 和 offload |
| `timing_s/testing`, `save_checkpoint` | 验证与保存开销 | 优化 test/save 频率 |
| `perf/throughput` | 每秒处理 token | 比较配置的工程效率 |
| GPU 显存/利用率 | 硬件占用 | 定位 OOM、CPU/I/O 等待和负载不均 |

## 二、本次 GRPO 与 DAPO 的可视化结论

1. **验证能力**：GRPO 从 52.7% 上升到峰值 69.75%，终点 68.75%；DAPO 从 53.6% 上升到 57.95%。按当前 run，GRPO 的能力提升更强，但应使用统一离线评测 seed 再做最终排名。
2. **训练 reward**：GRPO 后期大多高于 DAPO，但两者训练 batch 组成不同；DAPO 动态过滤会改变样本分布，因此 reward 曲线不能直接横比。
3. **Entropy**：GRPO 从约 0.56 降到 0.145，探索显著收窄；DAPO 在去 KL + 动态过滤下升至约 1.0 并维持，保留了更多探索。这是两种配置最显著的行为差异。
4. **长度与截断**：两者都没有长度爆炸。DAPO 后期截断率约 0.1%-0.5%，低于 GRPO 约 1%-3%，但“更短”必须与较低验证提升一起解释，不能单独视为更优。
5. **Policy clipping**：两者 `pg_clipfrac` 都约千分之一，DAPO 的 `clip_ratio_high=0.28` 几乎没有被触发；这次组合实验的差异主要不是 clip-higher。
6. **归因限制**：R4 同时更改了去 actor KL、动态过滤和非对称 clip，不是单变量实验。若要归因，应以 R2 为基线分别做 `no-KL only`、`filter only`、`clip-higher only` 消融。

## 三、建议的监控面板

1. 第一行：MATH500 mean@n、分难度准确率、训练 reward。
2. 第二行：response mean/p95、截断率、aborted ratio。
3. 第三行：entropy、KL、pg_clipfrac、grad norm。
4. PPO 额外一行：vf_loss、explained variance、vf_clipfrac、critic grad norm。
5. 工程页：step/gen/update/test/save 时间与 GPU 显存/利用率。

每张图只使用一个 y 轴；不同量纲拆成小图，避免双轴误导。每个算法固定颜色：GRPO 蓝色、DAPO 橙色。

## 四、离线多采样评测的命名

离线评测中每题生成 `n` 条时，必须区分：

| 指标 | 定义 | 解释 |
|---|---|---|
| `avg@n` | 所有题、所有 n 条响应的平均正确率 | 随机采样一次的期望正确率；本项目的主要比较指标 |
| `majority@n` | 每题 n 条多数投票后准确率 | 自洽投票能力；偶数 n 平票按错计 |
| `pass@n` | 每题 n 条中至少一条正确的比例 | 探索覆盖/能力上限，不能当稳定准确率 |
| `all_fail@n` | 每题 n 条全部错误的比例 | 完全不会做的题目比例 |
| `all_pass@n` | 每题 n 条全部正确的比例 | 稳定掌握的题目比例 |

旧版 `measure_pass_rate.py` 将“n 条响应的平均正确率”写成 `pass@1`；在统一离线汇总里该字段统一映射为
`avg@n`，避免与一次 greedy 生成的 pass@1 混淆。不同数据集使用不同 n 时，应同时标出 n，不能直接把
`pass@n` 与 `avg@n` 混在一列排名。
