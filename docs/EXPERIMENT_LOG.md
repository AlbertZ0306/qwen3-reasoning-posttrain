# 实验日志

> 每条记录：**目的 → 方法 → 判据 → 结论 → 对后续的影响**。
> 结论未出的标 🔄，被推翻的保留并标注，不删。
>
> 相关：[RL_POSTTRAIN_PLAN.md](../RL_POSTTRAIN_PLAN.md) · [PASS_RATE_METHODOLOGY.md](PASS_RATE_METHODOLOGY.md)
> · **[BASE_SFT_ROADMAP.md](BASE_SFT_ROADMAP.md)（当前主线）** · [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)（部分废弃）
>
> **2026-08-07 路线变更**：C0-C4 的全部标定结论继续有效，但起点模型从
> Qwen3-1.7B(instruct) 改为 **Qwen3-1.7B-Base + SFT 冷启动**。原因见 `BASE_SFT_ROADMAP.md` §0。

---

## 索引

| # | 实验 | 状态 | 一句话结论 |
|---|---|---|---|
| C0 | 环境探针（sm_120 可用性） | ✅ | FA2 与 vLLM 在 sm_120 上均可用，风险解除 |
| C1 | 存储分层实测 | ✅ | `${WORK_DIR}` 是 `/data1` 符号链接；页缓存预热才是关键 |
| C2 | pass rate 矩阵（4 模型 × 6 题集） | ✅ | Qwen3-1.7B + MATH L5 与 4B-Instruct + DAPO-17k 是仅有的两个可用组合 |
| E1a | 冒烟（thinking 模式） | ❌ 中止 | 配置与测量口径不一致，截断 61.5% |
| E1b | 冒烟（非思考） | ✅ | RL 有效：MATH500 20 步 +4.55 点；但长度增长 36%，需把上限提到 8192 |
| C3 | `gpu_memory_utilization` sweep | ✅ | **负结果**：0.5-0.9 差异 5.4% 在噪声内，0.9 未 OOM。保持 0.5 |
| C4 | `ppo_mini_batch_size` sweep | ✅ | **负结果**：比值 4→16 clipfrac 仅 0.10%→0.17%，距 5% 差 29 倍。E4 原设计作废 |
| C5 | horizon 探针（val 平台期） | ⏸ 挂起 | 路线变更，改由 Base+SFT 路线的阶段 3 顺带确定 |
| C6 | lr 探针（能否让 clip 生效） | ⏸ 挂起 | 由 Base+SFT 路线的**阶段 2 探针**替代（SFT 后模型熵更高，可能天然解决） |
| S1 | SFT 冷启动（1k/5k/20k） | ✅ | v2 三档已完成；1k 未学会终止，5k/20k 能终止但 L5 长度仍失控 |
| C7 | SFT 后长度/EOS 探针（8k/12k/16k） | ✅ | L1-L4 大体可用，L5 在 16k 下仍截断 24-27%；改走 L1→L4→L5 课程 RL |
| R1 | 课程 RL 可行性探针 | ✅ | 20k v2 + L1-L4：8步验证 54.2%→57.3%，截断 1.46%–4.98%，可训练 |
| R2 | 标准 GRPO 课程训练 | ✅ | 20k v2 + L1-L4，n=8/16k，100步；MATH500 52.7%→峰值 69.75%，终点 68.75%，长度稳定 |

---

## C0 — 环境探针：sm_120 可用性

**目的**　Blackwell RTX PRO 是 sm_120，flash-attn 官方主打 sm80/90，Megatron+TransformerEngine
支持不成熟。这三项决定训练后端选型，跑错要重来。

**方法**　三个最小探针：FA2 前向、vLLM 起 Qwen3-1.7B、PCIe 拓扑。

**结论**

| 项 | 结果 | 影响 |
|---|---|---|
| flash-attn 2.8.1 | ✅ `flash_attn_func` 正常 | `use_remove_padding=True` 可开，风险 R1 解除 |
| vLLM 0.11 | ✅ FlashAttention backend + FlashInfer sampling | rollout 后端确定 |
| GPU 互联 | **PHB，无 NVLink** | **rollout TP=1**；多卡并行一律用 DP 不用 TP |
| 单卡 KV cache | 1.7B/TP=1 拿到 37 GiB | 印证 TP=1 可行 |

**副产物**　`TORCH_CUDA_ARCH_LIST` 未设时 torch 会为所有可见架构编译，写进 `_common_env.sh`。

---

## C1 — 存储分层实测

**目的**　确定模型/数据/checkpoint 各放哪。

**方法**　`dd` + `iflag=direct` 绕开页缓存实测。第一次测忘了加 `direct`，`/data1` 命中缓存
报出 11 GB/s 的假数据，重测才对——**记录此坑**。

**结论**

| 路径 | 类型 | 写 | 读 |
|---|---|---|---|
| `/data1`（**`${WORK_DIR}` 是它的符号链接**） | NAS | 73 MB/s | 46 MB/s |
| `CPFS 卷（另一挂载点）` | CPFS | 204 MB/s | 790 MB/s |
| 页缓存 | RAM 503 GB | — | 11 GB/s |

**影响**
- 曾建议「把模型拷到 `/data2` 加速」——**错的**，符号链接指回 NAS，`cp` 直接报「同一文件」。
- 真正有效的是**页缓存预热**（`warm_cache`），11 GB/s 比 CPFS 还快一个数量级。
- checkpoint 统一写 `${CKPT_DIR}/`；2026-08-26 起不再向 `/data2` 写入。

---

## C2 — pass rate 矩阵

**目的**　在开跑 RL 前定量决定「模型 × 数据集」配对。判据不是 pass@1，而是
**有效率 eff@n**（采 n 条后 `0<正确数<n` 的占比）——GRPO 下只有这些 prompt 产生非零 advantage。

**方法**　4 模型 × 6 题集 × n=16，共 60 行。完整口径见 `PASS_RATE_METHODOLOGY.md`。

**结论**

| 推荐 | 组合 | pass@1 | eff@16 | 格式损失 |
|---|---|---|---|---|
| ★★★ | Qwen3-1.7B + MATH train L5 | 46.0% | 66.7% | 0.4% |
| ★★★ | Qwen3-4B-Instruct-2507 + DAPO-17k | 70.0% | 71.5% | 6.3% |
| ✗ | 4B-Instruct + MATH 任意档 | 89-99% | 3-21% | 天花板 |
| ✗ | 任意模型 + GSM8K（strict） | — | ≤31% | **最高 73.8%** |

**最重要的发现**　Qwen3-1.7B 在 GSM8K 上宽松口径 75.3%、verl 的 strict `####` 口径仅 **1.5%**。
模型会做但不按格式答。若照原计划用 GSM8K 冒烟，reward 近乎全 0、梯度为零，
会得到一个「跑通了但什么都没学到」的假成功。

**方法论副产物**
- 双口径打分（strict = RL 真实 reward，lenient = 能力上限），差值 = 格式损失
- 一次 n=16 用超几何分布精确换算 eff@4/8/16，不必重跑
- 截断率必报：截断→0 分→伪装成答错→误判「数据集太难」

---

## E1a — 冒烟（thinking 模式）❌ 中止

**目的**　打通 rollout→reward→advantage→update 全链路，拿 timing 基线。

**中止原因**　verl 的 `data.apply_chat_template_kwargs` 默认 `{}`，不传 `enable_thinking`；
Qwen3 模板**默认开启思考模式**。而 C2 全部测量用的是 `enable_thinking=False`。
**测量与训练跑在两个模式下**，导致据测量定的 `max_response_length=6144` 严重不足。

| | C2 测量（非思考） | E1a 训练（思考） |
|---|---|---|
| response 平均长度 | 1656 | **5237** |
| 6144 下截断率 | 0.8% | **49.9% → 61.5%** |

六成 rollout 被截断拿 0 分，reward 被「能否写完」主导而非「解得对不对」。

**保留价值**（`results/e1_thinking_aborted/`）：思考模式的 timing 基线
`step=816s | gen=520s(64%) | update_actor=192s(24%) | update_weights=2.9s`

**影响**　全部实验统一 `+data.apply_chat_template_kwargs.enable_thinking=False`。
**教训：测量口径与训练配置必须逐项核对，不能假定默认值一致。**

---

## E1b — 冒烟（非思考）✅

**目的**　同上 + 验证 E1a 的修复。

**改动**　`enable_thinking=False`（核心）、`ppo_mini_batch_size` 64→32、20 步。

**前 11 步结果**（步时后续会漂移，见下方 20 步结论）

| 指标 | E1a（思考） | E1b（非思考） | 判断 |
|---|---|---|---|
| `response_length/clip_ratio` | 61.5% | **0.29%** | ✅ 目标 <5% |
| `response_length/mean` | 5237 | 1295 | |
| **`timing_s/step`** | **816 s** | **158 s** | **5.2x**（优于外推的 3.1x） |
| gen | 520 s (64%) | 78 s (49%) | 6.7x |
| update_actor | 192 s (24%) | 50 s (32%) | 3.8x |
| `actor/entropy` | 0.229 稳定 | 0.250→0.259 稳定 | ✅ 无熵坍塌 |
| `actor/pg_clipfrac` | 0.13% | **0.09-0.12%** | ⚠️ 见下 |

**已确认的结论**
1. thinking 修复完全有效，截断从 61.5% 降到 0.29%
2. ~~预算重算：单 run 4.4h，13 run 57 GPU-小时~~ ← 基于早期 158s/步，**已被 20 步结论修正为 ≈90h**
3. **`ppo_mini_batch_size` 64→32 对 `pg_clipfrac` 无效**。我原先归因「更新次数太少」是**错的**——
   真正原因是策略移动幅度太小（`lr=1e-6`、`grad_norm≈0.18`、`ppo_kl~1e-5`），
   即便做 4 次更新，重要性比值仍贴在 1 附近，触不到 clip 边界。→ 催生 C4

### 20 步完整结论

**主指标：RL 确实在学**

| step | 0 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| **MATH500 val mean@4** | 69.55% | 69.40% | 71.95% | 72.00% | **74.10%** |

20 步 **+4.55 个点**，step 5 后单调上升。`lr=1e-6` 不保守，学得动。

> 训练 reward 反而无趋势（0.38-0.49 噪声）——每步从 2304 题抽不同的 128 题，
> train reward 主要被「这批抽到什么题」主导。**判断学习效果要看 val，不是 train reward。**

**长度增长：修正此前判断**

| step | 1 | 10 | 15 | 20 |
|---|---|---|---|---|
| `response_length/mean` | 1340 | 1500 | 1734 | **1819** |
| `clip_ratio` | 0.3% | 0.8% | 2.8% | 1.4-2.2% |

20 步长度 **+36%**，截断率 **涨 7 倍**。

此前基于 C2 的初始分布判断「6144 与 7168/8192 无差别」——在**初始分布上成立**，
但**低估了训练中的长度增长**。照此趋势 100 步后截断率很可能突破 5% 阈值。

→ **正式实验改用 `max_response_length=8192`**。成本几乎不涨（C2 实测 6144→98%、
8192→99% 的算力，多数序列提前 EOS），但给长度增长留出余量。

**步时漂移，预算重算**

| | step 1-10 | step 11-20 |
|---|---|---|
| `timing_s/step` | 158-184 s | **206-229 s** |
| `timing_s/gen` | 78-94 s | 104-120 s |

20 步平均 **211 s/step**（非早期观察到的 158s），且长度仍在涨。
**按 250 s/步保守估：单 run 100 步 ≈ 7h，13 run ≈ 90 GPU-小时。**
（此前文档写的 57h 基于 158s，偏乐观；最初的 103h 基于思考模式，偏悲观。）

**其他指标**

| 指标 | 起 → 终 | 判断 |
|---|---|---|
| `actor/entropy` | 0.2497 → 0.2166 | ✅ 缓降 13%，无坍塌；100 步需持续监控 |
| `actor/grad_norm` | 0.182 → 0.184 | ✅ 平稳 |
| `actor/pg_clipfrac` | 0.0010 → 0.0014 | ⚠️ 跑满 20 步仍是 0.1% 量级，**坐实 C4 的必要性** |

---

## C3 — `gpu_memory_utilization` sweep ✅

**目的**　当前 0.5 是保守猜测。E1b 实测训练峰值 `max_memory_reserved` 仅 36-40 GB / 72 GB，
**32 GB 长期闲置**。生成占 49% 的步耗时，KV cache 越大并发越高。

**为什么 0.5 不是必须**　verl hybrid engine 训推同卡，但开了 `free_cache_engine: True` + vLLM sleep，
两阶段峰值**不叠加**（抓到训练中时刻 GPU 仅占 12.7 GB，说明 vLLM 确实睡下去了）。

**方法**　0.5 / 0.7 / 0.8 / 0.9 各 6 步（丢第 1 步 warmup），`test_freq=-1`。
**必须串行且跑满 8 卡**——FSDP 按 GPU 数分片，卡数变了单卡显存占用也变，
少卡并行会改变被测量本身。

**判据**　`timing_s/gen`（该参数唯一影响的量）+ 是否 OOM。

**预期**　0.9 有较大概率 OOM（sleep 释放非瞬时，CUDA graph 部分无法 offload）。
看点是 0.7→0.8 收益是否仍在增长。

### 结论：**负结果——该参数在本配置下不起作用**

| util | gen(s) | update(s) | step(s) | 相对 0.5 | 状态 |
|---|---|---|---|---|---|
| 0.5 | 90.0 | 55.1 | 178.7 | 1.00x | OK |
| 0.7 | 85.9 | 54.5 | 173.4 | 1.05x | OK |
| 0.8 | 87.2 | 54.8 | 175.5 | 1.03x | OK |
| 0.9 | 85.1 | 54.3 | 172.6 | 1.06x | **OK，未 OOM** |

**全程差异 5.4% 且非单调**（0.8 比 0.7 慢）。逐步原值：

```
util=0.5:  82 84 80 97 96 92     ← 组内波动 18%
util=0.7:  80 79 78 89 92 91
util=0.8:  89 79 87 92 92 87
```

**组内波动（18%）是组间差异（5.4%）的 4 倍 → 这是噪声不是信号。**
（组内的上升趋势 80→92 与 E1b 同源：response 长度在训练中变长，非参数效应。）

**两个被推翻的预判**
1. ~~「0.9 有较大概率 OOM」~~ —— **错**。`free_cache_engine` + vLLM sleep 的显存回收比预估干净。
2. ~~「32 GB 显存长期闲置，很浪费」~~ —— **结论上错**。显存确实闲着，但 decode 是
   **显存带宽受限**，1.7B/TP=1 在 util=0.5 时并发度已把 GPU 打满，加 KV cache 无额外收益。

**决定：保持 `gpu_memory_utilization=0.5`。**
不是因为它快，而是收益不显著（全项目 13 run 仅省 1.7 GPU-小时，且统计上站不住）时
应留最大安全边际——E1b 已证明训练中 response 长度会涨 36%，训练侧显存需求随之上升。

---

## C4 — `ppo_mini_batch_size` sweep ✅

**目的**　**这是决定 E3/E4 能否成立的前置实验。**

E1b 实测 `pg_clipfrac` 稳定在 0.09-0.12%、`ppo_kl ~1e-5`，即 99.9% 的 token
重要性比值贴在 1 附近，**clip 几乎从不触发**。而 E3 的 clip-higher（0.2→0.28）
和 E4 的 GSPO/CISPO/GMPO 全都是在改「比值如何裁剪」——**比值恒为 1 时这些方法
在数学上相互等价**，会得到几条重合曲线，被误判成「这些方法没用」。

**为什么不调 lr**　DAPO / entropy-kl_cov / GSPO / CISPO 官方脚本全部 `lr=1e-6`。
区分各家的是 batch/mini **比值**：

| 来源 | batch/mini | 比值 |
|---|---|---|
| GRPO 原论文 | — | 1（μ=1 纯 on-policy） |
| verl 官方示例 | 512/128 ~ 256/32 | 2-8 |
| **DAPO** | **512/32** | **16** |
| entropy/kl_cov | 256/32 | 8 |

DAPO 的比值 16 与 clip-higher 是**配套**的：先制造足够的比值偏移，放宽上界才有意义。

**方法**　`train_batch_size` 固定 128，`ppo_mini_batch_size` = 32/16/8（比值 4/8/16），各 8 步。

**判据**　选使 `pg_clipfrac` 落入 **5-20%** 的最小比值。

**若无一档达标**　说明 Qwen3-1.7B 在 lr=1e-6 下天然低漂移，需重新论证 E4 可行性：
(a) 继续减小 mini（偏离所有论文口径）(b) 提高 lr（偏离公认 1e-6，需验稳定性）
(c) 承认该规模下 clip 类差异不可辨，把 E4 降级为负结果记录。

### 结论（2/3 档，mini=8 运行中）

| mini | 比值 | 更新/步 | `pg_clipfrac` | `ppo_kl` | `grad_norm` | entropy | reward |
|---|---|---|---|---|---|---|---|
| 64（E1a） | 2 | 2 | 0.13% | — | 0.09 | 0.229 | — |
| 32 | 4 | 4 | **0.096%** | 7.2e-6 | 0.178 | 0.2449 | 0.450 |
| 16 | 8 | 8 | **0.139%** | 2.3e-5 | 0.256 | 0.2393 | 0.461 |
| 8 | 16 | 16 | **0.173%** | 5.9e-5 | 0.374 | 0.2342 | 0.457 |

**三档单调，趋势真实但量级远远不够。**比值 4→16（4 倍更新次数）：
- `ppo_kl` 涨 8 倍（7.2e-6 → 5.9e-5）—— 策略确实被推动了
- `grad_norm` 涨 2.1 倍（0.178 → 0.374）
- **但 `pg_clipfrac` 只涨 1.8 倍（0.096% → 0.173%），距 5% 目标差 29 倍**

按 clipfrac ∝ 比值^0.45 的实测标度外推，要达到 5% 需要比值 ~10³ 量级（mini < 1），
**数学上不可能**。这不是「再调大一点就行」，是这条路根本不通。

> 同时注意：三档的 entropy（0.234-0.245）与 reward（0.450-0.461）几乎不变，
> 说明加大 off-policy 复用在本配置下**既没带来收益也没带来风险**——
> 它只是没有效果。因此基线取官方主流值 mini=32 即可。

**→ `ppo_mini_batch_size` 是个坏旋钮，推不动这个模型进入 clip 生效区间。**

### 对 E4 的影响：按原设计会得到四条重合曲线

在 ratio ≈ 1 的近 on-policy 区间，IS 家族各方法**在数学上退化为同一个东西**：

| 方法 | ratio≈1 时的形式 |
|---|---|
| vanilla PPO | `ratio × A` → `A × ∇log π` = REINFORCE |
| **CISPO** | `sg(clip(ratio)) × A × log π`，`clip(1)=1` → 同上 |
| **GMPO** | 几何平均 ratio ≈ 1 → 同上 |
| **GSPO** | 序列级 ratio ≈ 1，各 token 等权 → 同上 |
| clip-higher | 只影响 ratio>1.2 的 token（占 0.1%）→ 差异不可见 |

花 21 GPU-小时验证「它们相等」不是有价值的负结果，是**设计缺陷**。

### 三条出路（待选）

| 方案 | 做法 | 代价 |
|---|---|---|
| **A. 调 lr** | mini_batch 已证无效，改探 lr=3e-6/1e-5 找 clipfrac 进 5-20% 的值 | 偏离论文公认的 1e-6，需验稳定性。约 40 min 探针（→ C6） |
| **B. 加 `ppo_epochs`** | 2 或 4（经典 PPO 用 4-10，DAPO 用 1） | 同样偏离口径，但比调 lr 温和 |
| **C. 换 E4 对照对象** | 改比**优势估计器**：GRPO/RLOO/OPO/OTB/REINFORCE++。这些改的是 advantage 计算，**ratio≈1 时依然各不相同** | 放弃 IS 家族对照 |

**倾向 C + A**：E4 主体换成优势估计器对照（确定能出差异，且 verl 在这个维度支持最全——14 种，
RLOO/OPO/OTB 都是近两年工作）；另花 40 分钟做 lr 探针，若找到合适 lr 再把 IS 家族作为 E6 补上。

---

## C5 — horizon 探针（val 平台期）⏳

**目的**　`total_training_steps=100` 目前是拍的（对齐 DAPO 的 ≈5.9 epoch），无实测依据。
E1b 20 步就涨了 4.55 点且仍在上升，说明 100 步未必够；但也可能 60 步就见顶，多跑纯浪费。
**13 个 run 全部跑错长度的代价 = 要么看不出差异，要么浪费数十 GPU-小时。**

**方法**　E2 的 GRPO 基线直接跑 **250 步**（≈17 h），`test_freq=10`，其余按统一基线。
该 run 同时充当 E2 的 GRPO 臂，不浪费。

**判据**　三条曲线取拐点：
1. `val-core/.../acc/mean@4`（主判据）出现平台
2. `actor/entropy` 是否开始加速下滑（熵坍塌前兆）
3. `response_length/mean` 与 `clip_ratio`（长度爆炸 / reward hacking）

**产出**　全线统一的 `total_training_steps`，写回统一基线表。

---

## S1 — Base → SFT 冷启动（v1/v2）✅

**目的**　从 Qwen3-1.7B-Base 建立长 CoT、`\\boxed{}` 与对话终止格式，并比较
1k / 5k / 20k 冷启动数据量对后续 RL 的影响。

**数据准备**

- 来源：OpenR1-Math-220k `default`（Math-Verify 校验子集），93,733 条。
- 保留 `<think>...</think>`；assistant token ≤4096。
- v2 新增退化过滤：缺 `\\boxed{}`、重复行、连续重复、重复 20-gram。
- 固定 seed=1，三档嵌套：`1k ⊂ 5k ⊂ 20k`。
- 完整口径：`${DATA_DIR}/sft_coldstart/manifest.json`。

| 档 | 条数 | assistant token p50/p95/p99/max | 总 token |
|---|---:|---|---:|
| 1k | 1,000 | 2561 / 3915 / 4062 / 4093 | 2,548,686 |
| 5k | 5,000 | 2552 / 3925 / 4060 / 4096 | 12,698,671 |
| 20k | 20,000 | 2571 / 3917 / 4058 / 4096 | 51,143,349 |

**训练配置**　Qwen3-1.7B-Base，2 epochs，global batch=64，micro batch/GPU=2，
8×GPU FSDP，lr=1e-5，`SingleTurnThinkSFTDataset` 整体渲染后只对 assistant 计算 loss。
这一步避免 verl v0.8 的逐 message 渲染静默剥掉 `<think>`。

| 档 | steps | 最终 loss | checkpoint |
|---|---:|---:|---|
| 1k v2 | 30 | 0.45085 | `${CKPT_DIR}/s1_sft_1k_v2/global_step_30/huggingface` |
| 5k v2 | 156 | 0.42782 | `${CKPT_DIR}/s1_sft_5k_v2/global_step_156/huggingface` |
| 20k v2 | 624 | 0.41794 | `${CKPT_DIR}/s1_sft_20k_v2/global_step_624/huggingface` |

**失败与修复**

1. 20k 首次在 step 302 报 `seq_len=5419 > max_length=5120`。原因是过滤阈值只统计
   assistant，训练输入还包含 prompt 与模板 token。修正 `max_length=6144` 后从 Base 重跑完成；
   `truncation=error` 保留，未静默截断。
2. Base 的 generation config 只认 `<|endoftext|>`。SFT ckpt 统一修成
   `eos_token_id=[151645,151643]`、tokenizer EOS=`<|im_end|>`。
3. 1k 即使显式 `stop_token_ids=[151645]` 仍不终止：32 题、8192 上限下 69-75% 截断，
   仅 0-1/32 生成 `<|im_end|>`。这是数据量不足导致模型没学会终止，非推理后端配置错误。

---

## C7 — SFT 后 EOS 与长度探针（8k/12k/16k）✅

**目的**　在投入 RL 前验证 reward 不会被响应截断污染，并据此选择训练难度与课程顺序。

**方法**

- 5k/20k v2 分别在 MATH train 分档测试；thinking=True。
- 先以 8192/12288 测 EOS，再用 8 卡、n=8、max_tokens=16384 做最终长度探针。
- 行级分片后用逐题原始正确数、长度和截断数重新合并，不能直接平均百分比。
- 合并结果：`results/length16k/merged.json`。

**16k 合并结果**

| SFT | 难度 | pass@1 | 格式损失 | 截断率 | p50/p95 | eff@8 |
|---|---|---:|---:|---:|---|---:|
| 5k | L1 | 65.4% | 2.9% | 2.9% | 1316 / 11818 | 100.0% |
| 5k | L2 | 70.2% | 0.0% | 2.9% | 1444 / 8448 | 69.2% |
| 5k | L3 | 44.2% | 5.8% | 8.7% | 1562 / 16384 | 84.6% |
| 5k | L4 | 44.2% | 1.0% | 6.7% | 3280 / 16384 | 92.3% |
| 5k | L5 | 10.6% | 0.0% | **24.0%** | 7985 / 16384 | 46.2% |
| 20k | L1 | 83.7% | 1.0% | 1.0% | 1384 / 11371 | 69.2% |
| 20k | L2 | 82.7% | 0.0% | 0.0% | 1403 / 7268 | 38.5% |
| 20k | L3 | 64.4% | 1.0% | 6.7% | 2423 / 16384 | 53.8% |
| 20k | L4 | 53.8% | 1.0% | **4.8%** | 2875 / 16251 | 76.9% |
| 20k | L5 | 13.5% | 1.0% | **26.9%** | 9692 / 16384 | 38.5% |

**结论**

1. ~~「SFT 后继续固定用 MATH L5」~~ **暂时作废**：16k 下 L5 仍有约 25% 截断，
   直接 RL 会把“能否写完”混入 outcome reward。
2. 不能因此认定 L5 永久不可用。结果支持**课程 RL**：先用 L1-L4 提升推理和终止能力，
   定期重测各难度长度分布；L5 达到准入条件后再加入。
3. 20k v2 的 L4 已满足当前门槛（pass@1=53.8%、截断=4.8%、eff@8=76.9%）。
   L1-L3 能力较高但仍可作为课程池；为避免 L1/L2 天花板主导 batch，应按层级配额采样而非按原题量混合。
4. `stop_token_ids=[151645]` 对 5k/20k 没有一致收益，不能替代模型本身的终止学习。
5. 1k 作为有价值的失败档保留：说明约 2.55M assistant token / 2 epochs 不足以稳定建立长 CoT 终止格式。

**课程 RL 准入规则**

- 当前起点：20k v2，L1-L4 分层采样，`max_response_length=16384`。
- 每个 level 都记录 pass@1、eff@n、截断率和 response p50/p95，而非只报混合均值。
- 新难度加入条件：截断率 <5%，pass@1 位于约 10-85%，eff@n 有非退化信号。
- L5 每 10 个 RL step 做固定小样本探针；满足门槛后从 10% 配额逐步加入，而不是一次切换。
- 若任一已加入层级截断率 >10%，暂停升阶并检查长度增长/reward hacking。

---

## R1 — L1-L4 课程 GRPO 可行性探针 ✅

**目的**　验证 20k SFT 起点在 L1-L4 平衡课程池上能否进入 RL，而不把 L5 的长序列截断问题带入第一轮训练。

**配置**　20k v2 HF checkpoint；L1/L2/L3/L4 各 1280 条（总 5120，seed=1）；GRPO；thinking=True；
`train_batch_size=128`；`rollout.n=8`；`max_response_length=16384`；lr=`1e-6`；8×GPU；8 steps；step 4/8 做 MATH500 `mean@4` 验证。

**逐步结果**

| step | reward mean | response mean | 截断率 | entropy | pg_clipfrac | step time |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.6865 | 3792 | 4.00% | 0.5613 | 0.413% | 463s |
| 2 | 0.6768 | 4173 | 4.98% | 0.5796 | 0.365% | 493s |
| 3 | 0.6797 | 3892 | 3.03% | 0.5335 | 0.384% | 435s |
| 4 | 0.6641 | 4352 | 3.61% | 0.5323 | 0.366% | 488s |
| 5 | 0.7520 | 3540 | 2.93% | 0.5374 | 0.324% | 407s |
| 6 | 0.7461 | 3625 | 2.73% | 0.5040 | 0.281% | 395s |
| 7 | 0.6797 | 3924 | 3.91% | 0.5121 | 0.296% | 507s |
| 8 | 0.8135 | 3049 | 1.46% | 0.4779 | 0.300% | 324s |

验证：step 0 MATH500 mean@4=`54.2%`；step 4=`56.3%`；step 8=`57.3%`。

**结论**

1. ✅ 课程池可训练：8 步 reward 非零且 step 8 上升到 0.8135；验证从 54.2% 到 57.3%，方向与学习一致。
2. ✅ 长度健康：所有 step 截断率 1.46%–4.98%，未超过 5% 门槛；step 8 反而降至 1.46%。
3. ✅ 训练稳定：entropy 从 0.5613 降至 0.4779，但没有骤降；grad norm 约 0.13–0.16；ppo_kl 约 2.5e-5–8.5e-5。
4. ⚠ pg_clipfrac 仍仅 0.28%–0.41%，说明 IS/clip 家族在此规模仍可能差异很小；不能用它判断“没有学习”。
5. ⚠ step 4/8 验证额外耗时约 15–19 分钟；正式实验应采用轻量中间验证，终点再做完整验证。
6. L5 不是永久放弃：当前先以 L1-L4 训练；每 10 步重测 L5，达到截断率 <5% 后以 10% 配额加入。

**异常记录**　训练主体成功；结束阶段出现 W&B teardown `BrokenPipeError` 和 vLLM 资源清理 warning，不影响 8 步指标或 checkpoint（本 run `save_freq=-1`，没有保存训练后模型）。

---

## R2 — 标准 GRPO 课程训练 ✅

**目的**　验证 20k v2 SFT 起点在 L1-L4 平衡课程池上进行 100 步标准 GRPO 的学习曲线、稳定性与可比性基线。

**配置**　20k v2 checkpoint；训练池 `math_curriculum/train_L1_L4_balanced.parquet`；thinking=True；
`train_batch_size=128`；`rollout.n=8`；`max_response_length=16384`；GRPO；lr=`1e-6`；
`ppo_mini_batch_size=32`；actor KL loss 开启（coef=`0.001`）；reward KL 关闭；FSDP2；8×GPU；
`total_training_steps=100`；`test_freq=10`；`save_freq=50`。

**验证曲线（MATH500 mean@4）**

| step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean@4 | 52.7% | 57.4% | 62.0% | 63.1% | 65.4% | 66.3% | 67.65% | 68.2% | 69.45% | 69.75% | 68.75% |

**训练终点与曲线**

- 起点到 step 90：`52.7% → 69.75%`，绝对提升 **17.05 个百分点**。
- step 100 回落到 `68.75%`，但仍比起点高 **16.05 个百分点**；单个验证点的波动不能解释为确定性退化。
- reward 从早期约 0.70–0.75 上升到后期约 0.80–0.87；step 100 为 0.8164。
- response length 全程约 2600–4300；step 100 为 2897；截断率约 0.5%–5.3%，step 100 为 2.34%，没有长度爆炸。
- entropy 从 step 1 的 0.565 降至 step 100 的 0.145；没有跌到 0.05 以下，但探索空间已明显收窄，后续必须监控熵坍塌。
- `pg_clipfrac` 从约 0.38% 降至 0.125%，再次说明该规模、lr 下 clipping 信号很弱；不能用它否定 GRPO 学习。
- 单个普通 step 约 265–558 秒；验证 step 明显更慢；完整 100 步耗时约 11 小时 17 分钟。

**checkpoint**

- `${CKPT_DIR}/r2_grpo_curriculum_sft20k_n8_16k_until10/global_step_50/`
- `${CKPT_DIR}/r2_grpo_curriculum_sft20k_n8_16k_until10/global_step_100/`

**运行异常**　训练主体 100 步成功完成；结束时出现 W&B teardown `BrokenPipeError` 和 vLLM EngineCore 清理错误，发生在指标与权重已写完之后，不影响 step 100 数据或 checkpoint。

**阶段结论**

1. ✅ L1-L4 课程 GRPO 有效，验证集绝对提升约 16–17 个百分点。
2. ✅ 16k 上限对当前课程池足够，训练期截断率保持低位。
3. ⚠️ step 90→100 的小幅回落需要通过第二个 seed 或更长 horizon 复核。
4. ⚠️ entropy 已降至 0.145，不能立即无限延长同一配置；需要先做 PPO 对照或熵/课程诊断。
5. L5 暂不全量加入；下一实验可在 step 100 checkpoint 上以 10% 配额加入 L5，先跑短探针，若截断率 <5% 再扩大。

---

## R4 — DAPO 风格课程训练 ✅

**目的**　测试 DAPO 组合配置（动态过滤、上调 clip 上界、去 actor KL）在与 R2 GRPO 相同的 20k SFT + L1-L4 课程池上是否有效。

**配置**　`algorithm.adv_estimator=grpo`；`algorithm.use_kl_in_reward=False`；
`algorithm.filter_groups={enable:true, metric:acc, max_num_gen_batches:10}`；
`clip_ratio_low=0.2`、`clip_ratio_high=0.28`、`clip_ratio_c=3.0`；`actor.use_kl_loss=False`；
`loss_agg_mode=token-mean`；其余为 R2（thinking=True、n=8、max_response_length=16384、
train batch=128、mini=32、lr=1e-6、8×GPU）。

**配置问题与修复**　首次直接覆盖 `algorithm.filter_groups.*` 被 Hydra struct 模式拒绝；
改用 `+algorithm.filter_groups.*` 后通过。该修复和最终配置已保留在 `scripts/r4_dapo_curriculum.sh`。

**逐步训练摘要**

| step | reward mean | response mean | 截断率 | entropy | pg_clipfrac |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.7021 | 3932 | 4.10% | 0.5688 | 0.167% |
| 10 | 0.7217 | — | 3.61% | 0.6109 | 0.104% |
| 20 | 0.7188 | — | 4.39% | 0.7414 | 0.133% |
| 30 | 0.7451 | — | 1.27% | 0.8735 | 0.109% |
| 40 | 0.7344 | — | 0.29% | 1.0740 | 0.107% |
| 50 | 0.7344 | 3223 | 0.10% | 1.1021 | 0.101% |
| 60 | 0.7549 | 2705 | 0.29% | 0.9832 | 0.106% |
| 70 | 0.7109 | 2776 | 0.39% | 1.0779 | 0.105% |
| 80 | 0.7715 | 2727 | 0.39% | 1.0419 | 0.088% |
| 90 | 0.7441 | 2593 | 0.29% | 0.9301 | 0.094% |
| 100 | 0.7432 | 2729 | 0.49% | 0.9551 | 0.107% |

验证：初始 MATH500 `mean@4=53.6%`；step 50=`56.15%`；step 60=`57.0%`；
step 70=`56.5%`；step 80=`56.7%`；step 100=`57.95%`。

**结论**

1. ✅ DAPO 组合配置完整跑满 100 步，训练和 checkpoint 保存成功；step 50 与 step 100 checkpoint 均在 `${CKPT_DIR}/r4_dapo_curriculum_sft20k_n8_16k_100/`。
2. ✅ DAPO 的动态过滤/去 KL 配置没有破坏训练，截断率从 step 1 的 4.1% 降到后期约 0.1%–0.5%，entropy 保持在约 0.9–1.1，未出现 R2 后期的持续熵塌缩。
3. ⚠️ 与 R2 的验证不可直接作严格优劣结论：两次 run 的 step 0 已分别为 52.7% 和 53.6%，且验证采样存在噪声；需要统一 seed/评测或重复 seed。
4. ⚠️ DAPO 的 `pg_clipfrac` 仍约 0.1%，说明 `clip_ratio_high=0.28` 在当前 `lr=1e-6` 下没有真正成为主导差异；主要可观察收益来自去 KL/动态过滤/课程采样的组合，而非 clip 上界本身。
5. DAPO 运行时长约 10小时18分钟；后期普通 step 约 235–280秒，step 50/100 验证各额外约 5–7分钟。
6. 结束阶段存在 vLLM/Ray 清理期 warning，但不影响已写入的 step 100 指标和 checkpoint。

---

## 已定基线参数

| 参数 | 值 | 依据 |
|---|---|---|
| 模型 | Qwen3-1.7B | C2 |
| 训练集 | `math/train_L5.parquet`（2304 题） | C2：eff@16 66.7%，格式损失 0.4% |
| 评测集 | `math500/test.parquet`（500 题） | C2：L5 起点 44.5%，头顶 55%；500 题统计功效 |
| `enable_thinking` | **False** | E1a |
| `train_batch_size` | **128** | 见下 |
| `rollout.n` | 16 | C2：eff@16 66.7% vs eff@8 55.7% |
| `max_response_length` | **8192** | C2 定 6144，**E1b 修正**：训练中长度 20 步涨 36%、截断涨 7 倍，需留余量 |
| `tensor_model_parallel_size` | 1 | C0：PHB 无 NVLink |
| `lr` | 1e-6 | 论文公认值（DAPO/entropy/GSPO/CISPO 全线一致） |
| `ppo_mini_batch_size` | **32** | C4：32/16/8 对 clipfrac 无实质影响，取官方主流值（verl 示例比值 2-8） |
| `gpu_memory_utilization` | **0.5** | C3：0.5-0.9 差异在噪声内，取最大安全边际 |
| `total_training_steps` | 待 C5 定 | 用 E2 GRPO 基线跑 250 步找 val 平台期 |

### `train_batch_size` 为什么是 128 而非 256

固定算力下 `batch × steps` 是常量，两者跑同样多样本，差别在怎么切：

| | 128 | 256 |
|---|---|---|
| 单步序列数 | 2048 | 4096 |
| 步/epoch（2304 题） | 18 | 9 |
| 同算力下 step 数 | **100** | 50 |
| 单步耗时 | ~158 s | ~316 s |

1. **策略迭代次数翻倍**。RL 里策略迭代次数比单次梯度精度更重要，只要 batch 不小到梯度噪声失控——
   `n=16` 下 128 prompt 已是 2048 条序列，噪声足够低。
2. **曲线分辨率翻倍**。E2-E4 要判断「曲线在第几步分叉」，50 个点太粗。
3. 2304 题下 256 只有 9 步/epoch，100 步 = 11 epoch，数据重复度偏高。

两者都整除 2304，也都整除全部 mini 候选（8/16/32/64）。

### step 的确切含义

`ray_trainer.py:1422-1423, 1753`：`global_steps` 每个 dataloader batch 加 1，
即 **1 step = 1 次 rollout**，不是 1 次梯度更新。

```
优化器更新次数 = ppo_epochs × train_batch_size / ppo_mini_batch_size
```

`total_training_steps=100` + 128/32 → **100 次采样、400 次梯度更新**。

**由此引出的可比性要求**：若各臂用不同 mini_batch，同样跑 100 步则梯度更新次数不同
（DAPO mini=8 会是基线 mini=32 的 4 倍），差异无法归因到算法。
**所以全部 13 个 run 锁死同一组 (128, mini)**，C4 定完即冻结。

---

## R5 — 四模型统一数学/科学离线评测 ✅

**目的**　把 SFT-20k、GRPO-100、PPO-100、DAPO-100 放在相同 thinking 采样口径下，验证 MATH500
排序是否能泛化到更新竞赛数学、本科科学计算和通用 STEM，并量化相对 SFT 起点的绝对增益。

**时间与完整性**　2026-09-01 00:52–07:23，8× RTX PRO 5000。新增 10 个 benchmark、每模型
2598 个唯一 prompt，共 10,392 个 prompt；MATH500 另补 SFT-20k 500 题。`completeness.json` 门禁通过：
40/40 模型×数据集单元完整、missing=0、unexpected=0、duplicates=0、parse errors=0、protocol variants=1。
所有 GPU 已释放。

**协议**
- `enable_thinking=True, temperature=1.0, top_p=1.0, seed=0`。
- AIME24/25、AMC23、BeyondAIME、HMMT25、BrUMO25：`n=8`；Minerva-Math、OlympiadBench：`n=4`；
  SciBench、MMLU-Pro STEM：`n=1`。
- 长度上限依次为 16k（高难小集）、8k（AMC/Minerva/SciBench）、12,288（OlympiadBench）、
  4096（MMLU-Pro）。MATH500 保持 `n=8, max_tokens=16384`。
- MMLU-Pro STEM 固定 seed=0，每类 100 题：math、physics、chemistry、engineering、biology、computer science、health。
- SciBench 主指标按官方 5% relative tolerance，另报严格 `1e-4`；数学用 math-verify；MCQ 用确定性选项提取。
- 主指标写作 `avg@n`：n 条响应的平均正确率。旧 MATH500 JSON 的 `pass@1` 在汇总时映射为 `avg@8`。

**主结果（avg@n）**

| 数据集 | SFT-20k | GRPO-100 | PPO-100 | DAPO-100 |
|---|---:|---:|---:|---:|
| MATH500 | 53.50% | **69.00%** | 67.07% | 57.88% |
| AIME 2024 | 1.67% | **9.17%** | 7.08% | 4.58% |
| AIME 2025 | 3.75% | **11.25%** | 10.00% | 3.33% |
| AMC 2023 | 29.69% | **40.94%** | 40.00% | 33.12% |
| BeyondAIME | 0.88% | **1.88%** | 1.00% | 0.88% |
| HMMT Feb 2025 | 0.00% | 1.25% | **2.08%** | 0.42% |
| BrUMO 2025 | 7.50% | 9.17% | **10.00%** | 6.67% |
| Minerva-Math | 21.97% | **28.03%** | 27.02% | 24.63% |
| MMLU-Pro STEM | 35.00% | 45.00% | **47.14%** | 39.43% |
| SciBench | 21.68% | **34.83%** | 30.64% | 26.16% |
| OlympiadBench | 21.07% | **34.16%** | 30.53% | 23.44% |

11 个 benchmark 的非加权宏平均：SFT 17.88%、**GRPO 25.88%**、PPO 24.78%、DAPO 20.05%。
去掉已用作训练内验证的 MATH500 后，10 个新 benchmark 宏平均仍是：SFT 14.32%、**GRPO 21.57%**、
PPO 20.55%、DAPO 16.27%。因此 GRPO 的优势不是 MATH500 单一数据集过拟合。

**关键结论**
1. **GRPO 综合第一**：11 集中 8 集最高；相对 SFT 在 MATH500 +15.50pp、SciBench +13.15pp、
   OlympiadBench +13.09pp、MMLU-Pro STEM +10.00pp。数学 RL 同时提升了物理/化学/生物等 STEM 推理，
   未观察到通用科学能力遗忘。
2. **PPO 接近且通用 STEM 最强**：MMLU-Pro STEM 47.14% 为全模型最高，七类均比 SFT 高；HMMT、
   BrUMO 也居首。但综合略低于 GRPO，且长题截断更严重。
3. **DAPO 更稳定但能力增益小**：全部 benchmark 相对 SFT 宏平均约 +2.17pp，远低于 GRPO +8.00pp；
   但截断显著最低，例如 OlympiadBench 1.82%、SciBench 6.50%、MMLU-Pro 14.14%。这与训练时高熵、
   低截断一致：保留探索/终止稳定性，却没有在 100 步内转化为同等正确率。
4. **极难新鲜题仍未解决**：BeyondAIME 全部模型 ≤1.88%，HMMT ≤2.08%。AIME 每年仅 30 题且
   95% CI 很宽（如 GRPO AIME25 3.3%–20.8%），不能用单个小集合宣称显著胜出。
5. **长度上限仍污染绝对分数**：OlympiadBench 截断为 SFT/GRPO/PPO/DAPO = 25.45/20.66/30.38/1.82%；
   SciBench = 39.45/32.23/21.68/6.50%；MMLU-Pro = 41.29/35.14/26.86/14.14%。当前排序可作固定预算下的
   系统比较，但不能把高截断模型的分数视为能力上限；论文兼容评测应提高上限并复测。
6. **SciBench tolerance 敏感**：5% 主指标为 21.68/34.83/30.64/26.16%，严格 `1e-4` 仅
   13.15/19.65/16.91/14.60%。后续报告必须同时标出 tolerance。

**分领域观察**
- OlympiadBench：GRPO 在 Algebra/Combinatorics/Geometry/Number Theory 均第一（42.5/21.8/31.6/34.4%）。
- SciBench：GRPO 在 10 个 textbook source 中 9 个第一；DAPO 仅在 Matter 与 PPO 并列，统计类 DAPO 接近 GRPO。
- MMLU-Pro：PPO 在 chemistry、computer science、engineering、health、physics 第一；GRPO 在 biology、math 第一。

**评分与调度修复**
- Qwen3 偶尔在模板自带 `<think>` 后开启第二个未闭合 `<think>`，但仍生成显式 final/`\\boxed{}`。
  初版 extractor 将其误记为 extraction failure。raw text 全部保留，最终 merge 使用当前确定性 scorer 重评；
  4418 个原 extraction failure 中 1096 个成功解析，75 个被恢复为正确（66 个严格格式正确）。
- 额外加速 worker 曾与主 worker 同写 SFT OlympiadBench 第一 shard，产生 72 个重复行。发现后停止重复 worker，
  按 prompt key 原子去重并 resume；最终该 shard 337/337 唯一，完整性门禁为 duplicates=0。
- driver 因该辅助 worker 被手动终止而记录 `worker_fail=1`，这是调度恢复状态，不是评测失败；最终门禁 PASS 才是
  数据完成判据。

**产物**
- 原始逐响应：`results/reasoning_suite_20260901/raw/`
- 固定 revision/ID/hash：`results/reasoning_suite_20260901/manifests/`
- 汇总：`results/reasoning_suite_20260901/summary/{summary.md,comparison.csv,by_subject.csv,all_results.json,completeness.json}`
- 可复现脚本：`scripts/eval_reasoning_suite.py`、`scripts/eval_reasoning_suite_until10.sh`、
  `scripts/merge_reasoning_suite.py`

---

## 工程坑记录

| 坑 | 症状 | 处理 |
|---|---|---|
| `nohup bash` 不继承 conda | `ModuleNotFoundError: numpy` | 用 `_common_env.sh` 的 `$PY` 绝对路径 |
| `pkill -f xxx.py` 自匹配 | 把自己所在 shell 杀了 | 按 PID kill，或 `[x]xx.py` 方括号 |
| vLLM EngineCore 成孤儿 | 父进程死后仍占 64 GB 显存 | `nvidia-smi --query-compute-apps=pid` 捞出来 `kill -9` |
| `dd` 不加 `iflag=direct` | 命中页缓存，测出 11 GB/s 假值 | 测裸盘必须 direct |
| tensorboard 路径 | 不在 ckpt 目录 | 默认 `verl-v080/tensorboard_log/<project>/<exp>/` |
| 配置 key 拼错 | `total_steps` 不存在 | 正确是 `trainer.total_training_steps` |
| MATH500 的 `level` 是 int | `{k:12s}` 对 int 报错 | 格式化前 `str(k)` |
