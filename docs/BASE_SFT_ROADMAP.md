# 从 Base 出发的完整后训练路线

> **主线文档**。取代 `EXPERIMENT_PLAN.md` 的 instruct 路线（该文档保留，见 §8 废弃说明）。
> 依据：`EXPERIMENT_LOG.md` C0-C4 的全部标定结论 + `PASS_RATE_METHODOLOGY.md` 的选型数据。
> 日期：2026-08-07

```
Qwen3-1.7B-Base ──SFT(冷启动)──► SFT ckpt ──RL──► 最终模型
     ↑ 2.5%              ↑ 1k/5k/20k 三档        ↑ 算法对照
   (MATH500 L5)                                 (E2/E3/E4)
```

---

## 0. 为什么改走这条路线

### 0.1 直接动因：C4 证伪了 instruct 路线上的一部分实验

C4 实测 `pg_clipfrac` 在 `ppo_mini_batch_size` = 32/16/8 三档下分别为 0.096% / 0.139% / 0.173%，
距健康区间 5-20% 差 **29 倍**，且按实测标度外推需要比值 10³ 量级（数学上不可能）。

在 ratio ≈ 1 的近 on-policy 区间，clip 家族**在数学上退化为同一个 REINFORCE**：

| 方法 | ratio≈1 时 |
|---|---|
| vanilla PPO | `ratio × A` → `A × ∇log π` |
| CISPO | `sg(clip(1)) × A × log π` → 同上 |
| GMPO | 几何平均 ≈ 1 → 同上 |
| GSPO | 序列级 ratio ≈ 1 → 同上 |

> **但要精确**：受影响的只有 clip 家族（E4 三个 run + E3 的 ②clip-higher），共 4 个 run。
> E2（PPO vs GRPO）、E3 的 ①去KL/③动态采样/④token-mean、以及优势估计器对照
> **都不依赖 clip 触发，在 instruct 路线上依然成立**。
> 「Qwen3-1.7B 体现不出算法差异」这个说法过宽了。

### 0.2 真正的理由：这四条比"救 clip 家族"更硬

**① 项目完整性。** `Base → SFT(冷启动) → RL` 是工业界真实的后训练链路。
从 instruct 起步等于跳过最需要工程判断的一段：冷启动数据配比、SFT 与 RL 的相互作用、
输出格式如何建立。这些恰恰是最有迁移价值的经验。

**② 提升空间大一个量级。** C2 实测：

| 起点 | MATH500 L5 pass@1 | eff@16 | 说明 |
|---|---|---|---|
| Qwen3-1.7B-Base | **2.5%** | 32.5% | 未经后训练 |
| Qwen3-1.7B (instruct) | 44.5% | 67.5% | Qwen 已充分后训练，可挖空间有限 |

**③ 研究问题更有价值。** 「冷启动数据量与 RL 涨幅呈倒 U 型」比
「GSPO 和 CISPO 在 1.7B 稠密模型上谁强」更有意思，也更可讲述。

**④（假说，需验证）可能顺带救活 clip 家族。**
instruct 模型经大量后训练，输出分布尖锐（实测熵仅 0.22-0.25），策略难被推动。
刚 SFT 完的模型熵更高、离 RL 最优更远，梯度更大 → clipfrac 有希望上去。
**这是假说不是结论**，§4 的探针专门验证它。

---

## 1. 数据选型：为什么是 OpenR1-Math-220k

### 1.1 冷启动数据要满足什么

冷启动（cold start）的作用不是"教会模型做数学"，而是**把策略推到 reward 非退化的区域**。
C2 已经量化了这个问题：Base 在 MATH L5 上 pass@1 仅 3.0%，
且**不产 EOS**（截断 1.7%，p95=5562 vs instruct 的 2950）。
reward 近乎全 0、梯度为零，RL 无从下手。

所以选型判据是三条，按重要性排序：

1. **领域对齐** —— 与下游 RL 任务同域，避免 domain confound
2. **格式对齐** —— 建立可被 reward function 解析的输出格式（本项目是 `\boxed{}`）
3. **规模可分层** —— 能从同一来源抽出 1k/5k/20k，保证"同源不同量"的干净消融

### 1.2 候选与取舍

| 数据集 | 规模 | 特点 | 结论 |
|---|---|---|---|
| **OpenR1-Math-220k** | 220k | HuggingFace Open-R1 项目；DeepSeek-R1 蒸馏的数学长 CoT；含 Math-Verify 校验过的 `verified` 子集 | ✅ **主选** |
| OpenThoughts-114k | 114k | 数学 + 代码 + 科学混合 | ❌ 领域混杂，对 math-only 的 RL 引入 domain confound |
| Bespoke-Stratos-17k | 17k | R1 蒸馏，质量高 | ❌ 撑不起 20k 档 |
| s1K | 1000 | 极致精选，test-time scaling | ❌ 无法从同源扩到 20k，破坏"同源不同量"控制 |
| LIMO | 817 | "Less is More for Reasoning" | ❌ 同上 |
| NuminaMath-CoT | 860k | R1 之前的**短** CoT | ❌ 不建立长推理格式，冷启动效果弱 |
| Light-R1-SFT | 分阶段 | 先易后难的课程式 SFT | ⏸ 有价值但引入课程变量，留作后续 |

**选 OpenR1-Math-220k 的五条理由**

1. **纯数学**，与下游 MATH L5 同域 —— 消融结果可归因到"数据量"而非"领域配比"
2. **R1 蒸馏的长 CoT**，正是 RL 要优化的推理格式
3. **有 Math-Verify 校验子集** —— 答案错误的 CoT 会教坏模型，质量必须可控
4. **220k 足够分层** —— 1k/5k/20k 三档互不重叠，且远未耗尽
5. **可溯源** —— 开放许可、生成流程公开，实验可复现

### 1.3 学界/业界的实际做法

冷启动数据量在实践中跨越三个数量级，形成一条光谱：

| 来源 | 冷启动规模 | 做法 |
|---|---|---|
| **DeepSeek-R1** | 数千条 | few-shot prompting + R1-Zero 输出人工筛选，论文原文是 "thousands of cold-start data" |
| **s1 (Stanford)** | **1,000** | 极致精选，主张质量 >> 数量，1k 条即可激活推理 |
| **LIMO** | **817** | 同上，"Less Is More for Reasoning" |
| **Light-R1** | 数万，分阶段 | 课程式，先易后难 |
| **Open-R1 (HuggingFace)** | **220k** | R1 复现的开放标准，规模优先 |
| **Qwen / 工业界** | 数十万~百万 | 大规模合成 + 拒绝采样 |

**我们的 1k / 5k / 20k 三档正好覆盖这条光谱的主要区间**
（s1/LIMO 量级 → DeepSeek-R1 量级 → Open-R1 量级的下沿）。
这正是"倒 U 型"假说值得验证的原因：**如果 s1 的 1k 就够，那 20k 的额外 SFT
可能反而压低策略熵、锁死 RL 的探索空间**。这是一个学界尚有争议的问题。

---

## 2. ⚠️ 最大的技术风险：长度陷阱

**这一步必须在 SFT 之前做，否则会重蹈 E1a 的覆辙。**

E1a 的教训：思考模式下 response 均长 5237 token → `max_response_length=6144` 时
**61.5% 被截断** → 截断拿 0 分 → reward 被"能否写完"主导而非"解得对不对"。

**R1 蒸馏的 CoT 通常比这更长**（常见 4k-16k token）。
若直接拿 OpenR1-Math-220k 原样 SFT，模型会学会产出超长轨迹，
RL 阶段的截断率会再次爆炸，而且这次是我们**自己教出来的**。

### 应对（按顺序执行）

```
Step 1  下载后先测 token 长度分布（p50/p95/p99/max）   —— 不占 GPU，几分钟
Step 2  据此决定：按长度过滤 vs 提高 max_response_length
Step 3  三档消融必须用同一套过滤口径，否则不可比
```

**过滤阈值的定法**：让 SFT 数据的 p95 落在 `max_response_length` 的 60% 以内，
给 RL 阶段的长度增长留余量（E1b 实测 20 步长度涨 36%）。
当前 `max_response_length=8192` → SFT 数据 p95 应 ≤ 5000 左右。

若过滤后样本量不足 20k，则要么放宽阈值 + 提高 `max_response_length`（算力代价），
要么把最大档从 20k 降到实际可用量并在文档中记录。

---

## 3. 阶段 1：SFT 冷启动

### 3.1 数据准备（不占 GPU，可与其他任务并行）

```bash
export HF_ENDPOINT=https://hf-mirror.com
D=${DATA_DIR}
hf download open-r1/OpenR1-Math-220k --repo-type dataset --local-dir $D/openr1_math

# 1) 测长度分布 → 定过滤阈值
# 2) 优先取 verified 子集
# 3) 按固定 seed 抽样 1k / 5k / 20k，三档嵌套（1k ⊂ 5k ⊂ 20k）
#    嵌套抽样保证差异只来自"多出来的数据"，不来自"换了一批数据"
# 4) 转成 verl SFT 格式：messages 列（role/content）
```

**为什么三档要嵌套**：若 1k 和 5k 是独立随机抽样，差异里混入了样本选择的方差。
嵌套（5k 包含 1k 的全部）后，5k 相对 1k 的增量就纯粹是"多了 4k 条数据"。

### 3.2 SFT 配置

verl 入口：`verl.trainer.sft_trainer`（torchrun 启动，非 Ray）

```bash
data.messages_key=messages
data.max_length=<由 §2 长度分布定>
data.truncation=error            # 宁可报错也不静默截断
data.use_dynamic_bsz=True
data.max_token_len_per_gpu=8192
model.path=${MODEL_DIR}/Qwen3-1.7B-Base
optim.lr=1e-5                    # SFT 用 1e-5，比 RL 的 1e-6 大一个量级
trainer.total_epochs=2
```

**⚠️ 与 RL 侧必须统一的一项**：`data.apply_chat_template_kwargs`。
SFT trainer 也有这个旋钮，默认 `{}` → Qwen3 模板默认开启思考模式。
**E1a 就是栽在这里**。SFT 和 RL 两侧必须同为 `enable_thinking=False`，
否则 SFT 教出来的格式和 RL 采样时的格式对不上。

### 3.3 SFT 后必须验证的四项

每个 ckpt（1k/5k/20k）跑一次 `scripts/measure_pass_rate.py`：

| 指标 | 期望 | 不达标的含义 |
|---|---|---|
| **产 EOS** | 截断率 <5% | SFT 没教会终止 → RL 会被截断污染 |
| **格式** | 格式损失 <15% | 输出不含 `\boxed{}` → reward 打不出来 |
| pass@1 | 落在 20-60% | 太低 = RL 无从下手；太高 = 天花板 |
| **eff@16** | >40% | 低于此则大半算力跑零梯度组 |

**这一步是硬门槛**——任何一档不达标就不能进入 RL，否则浪费数十 GPU-小时。

---

## 4. 阶段 2：RL 可行性探针（40 分钟，投入 78 小时前的保险）

从 **5k 档**（中间档）的 ckpt 起，跑 8 步 GRPO，只看四个数：

| 判据 | 阈值 | 不达标怎么办 |
|---|---|---|
| `response_length/clip_ratio` | <5% | 加大 `max_response_length` 或收紧 SFT 长度过滤 |
| `actor/pg_clipfrac` | **是否 >1%** | ← **这条决定 clip 家族（E4/E3②）能否复活** |
| `critic/rewards/mean` | 非全 0 | 格式或难度有问题，回到阶段 1 |
| `actor/entropy` | 与 instruct 对比 | 验证 §0.2④ 的假说 |

**这是整条路线的关键决策点**：
- `pg_clipfrac > 1%` → clip 家族有救，E4 恢复 IS 家族对照（GSPO/CISPO/GMPO）
- 仍 <0.5% → 坐实"该规模下 clip 类不可辨"，E4 改为**优势估计器对照**
  （`grpo` / `rloo` / `opo` / `optimal_token_baseline` / `reinforce_plus_plus`——
  这些改的是 advantage 计算，ratio≈1 时依然各不相同）

方法论上这和 C2/C3/C4 一脉相承：**先花小钱测，再投大钱跑。**

---

## 5. 阶段 3：冷启动消融（主线实验，~28 h）

| 臂 | 起点 | 目的 |
|---|---|---|
| **A** | Qwen3-1.7B-Base 直接 RL | **Zero-RL 基线**（R1-Zero 路线）。C2 实测 pass@1 3.0%、eff@16 27.3%，能否训起来本身就是结论 |
| **B** | Base + 1k SFT | 轻量冷启动（s1/LIMO 量级） |
| **C** | Base + 5k SFT | 中等（DeepSeek-R1 量级） |
| **D** | Base + 20k SFT | 重度（Open-R1 量级） |
| **参考** | Qwen3-1.7B instruct（E1b 已有） | 官方充分后训练的上界 |

### 要记录的四组量

1. **RL 起点分数**（SFT 的直接收益）
2. **RL 涨幅** = 终点 − 起点 ← **冷启动的隐性代价体现在这里**
3. **`actor/entropy` 起始值与衰减速度** ← 假说：SFT 越多，起始熵越低、探索空间越窄
4. 最终 MATH500 **按 L1-L5 分档**成绩（L1 已饱和 94%，混在总分里会稀释）

### 预期结论（待验证）

**冷启动数据量与 RL 涨幅呈倒 U 型**：太少则 reward 退化、RL 起不来；
太多则策略熵被压低、探索空间提前锁死，RL 反而涨不动。
若 s1/LIMO 的主张成立，**1k 档的 RL 涨幅应该不输甚至优于 20k 档**。

---

## 6. 阶段 4：算法对照（~50 h）

在阶段 3 选出的最佳 ckpt 上进行。设计沿用 `EXPERIMENT_PLAN.md` §2，
但**起点从 instruct 换成 SFT ckpt**：

| 实验 | 内容 | C4 的影响 |
|---|---|---|
| E2 | PPO vs GRPO | ❌ 不受影响 |
| E3 | DAPO 四板斧增量：①去KL ②clip-higher ③动态采样 ④token-mean | ②取决于阶段 2 的 clipfrac |
| E4 | IS 家族 **或** 优势估计器对照 | **由阶段 2 决定** |

---

## 7. 继承的标定结论（无需重做）

C0-C4 的结论与起点模型无关，全部继续有效：

| 参数 | 值 | 来源 |
|---|---|---|
| 训练后端 / rollout TP | fsdp2 / TP=1 | C0（PHB 无 NVLink） |
| checkpoint 路径 | `${CKPT_DIR}/` | 2026-08-26 统一迁回 `/data1`，不再向 `/data2` 写入 |
| 页缓存预热 | `warm_cache` | C1 |
| RL 训练集 / 评测集 | MATH train L5 / MATH500 | C2 |
| `enable_thinking` | **False**（SFT 与 RL 两侧统一） | E1a |
| `train_batch_size` | 128 | E1b |
| `rollout.n` | 16 | C2（eff@16 66.7% vs eff@8 55.7%） |
| `max_response_length` | 8192 | E1b（长度 20 步涨 36%） |
| `gpu_memory_utilization` | 0.5 | C3（0.5-0.9 差异在噪声内，取最大安全边际） |
| `ppo_mini_batch_size` | 32 | C4（32/16/8 无实质差异，取官方主流值） |
| 评测主指标 | MATH500 **L4+L5** 的 `mean@4` | C2（L1 已饱和 94.1%） |
| 学习效果判据 | **val，不是 train reward** | E1b |
| 单步预算 | ~250 s/步 | E1b |

**⚠️ 唯一需要重测的**：`max_response_length` 和长度分布。
SFT 数据的长度会重塑模型的输出长度，8192 这个值基于 instruct 模型实测，
SFT 后必须用阶段 1 §3.3 的 pass rate 重新确认。

---

## 8. 废弃与保留说明

**原则：废弃的方案全部保留，标注废弃原因。** 负结果和走过的弯路同样是项目资产。

| 文档/实验 | 状态 | 废弃原因 | 保留价值 |
|---|---|---|---|
| `EXPERIMENT_PLAN.md` | **部分废弃** | 其 instruct 起点路线被本文档取代 | §3 评测协议、§4 监控阈值、§5 checkpoint 策略**全部仍然有效**，本文档直接引用 |
| E1a（thinking 模式冒烟） | ❌ 中止 | `apply_chat_template_kwargs` 默认开启思考模式，与 C2 测量口径不一致，截断 61.5% | 思考模式的 timing 基线（step=816s）；**教训写进 §3.2**——SFT 侧同一个坑 |
| E4 原设计（IS 家族对照） | ⏸ 挂起 | C4 证明 clipfrac 恒 0.1%，四方法数学上退化为同一个 REINFORCE | 阶段 2 探针若显示 clipfrac>1% 则**恢复**；否则改优势估计器对照 |
| E3 的 ②clip-higher | ⏸ 挂起 | 同上 | 同上 |
| "提高 `gpu_memory_utilization` 能加速" | ❌ 证伪 | C3：0.5-0.9 差异 5.4% 在噪声内（组内波动 18%），0.9 也未 OOM | 结论：decode 是显存带宽受限，KV cache 不是瓶颈 |
| "减小 `ppo_mini_batch_size` 能提高 clipfrac" | ❌ 证伪 | C4：比值 4→16，clipfrac 仅 0.096%→0.173% | 外推需比值 10³ 量级，路不通；连带证伪方案 B（加 `ppo_epochs`，同一机理） |
| "模型拷到 `/data2` 加速" | ❌ 证伪 | C1：`${WORK_DIR}` 是指向 `/data1` 的符号链接 | 真正有效的是页缓存预热（11 GB/s） |
| "用 GSM8K 冒烟" | ❌ 证伪 | C2：strict `####` 口径下格式损失 73.8%，reward 近乎全 0 | 催生了双口径打分方法论 |

---

## 9. 执行顺序与状态

| # | 步骤 | 占 GPU | 预计 | 状态 |
|---|---|---|---|---|
| 1 | 下载 OpenR1-Math-220k default/verified | ❌ | 已完成 | ✅ |
| 2 | 测长度并定 assistant ≤4096 | ❌ | 已完成 | ✅ |
| 3 | v2 质量过滤 + 嵌套抽样 1k/5k/20k | ❌ | 已完成 | ✅ |
| 4 | SFT v2 × 3 档 | ✅ | 约 1 h | ✅ |
| 5 | EOS + 8k/12k/16k 分档验证 | ✅ | 已完成 | ✅ |
| 6 | **课程 RL 可行性探针：20k v2 + L1-L4** | ✅ | R1 8步完成，GRPO 可训练 | ✅ |
| 7 | 课程冷启动消融与 L5 升阶 | ✅ | R2/R4 100步完成；L5 仍待升阶探针 | ⏳ |
| 8 | 算法对照 E2/E3/E4 | ✅ | GRPO 与 DAPO 已有100步基线；PPO待修复 critic 后重测 | ⏳ |

> 2026-08-26 更新：原定“固定 MATH L5 直接 RL”被长度探针否决。当前路线改为
> **L1-L4 分层课程起步，训练中持续探测 L5，满足截断率与有效率门槛后再逐步加入**。
> 每一步训练/测试的配置、结果、失败与修复统一记录在 `EXPERIMENT_LOG.md` S1/C7。
