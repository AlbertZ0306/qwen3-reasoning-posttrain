# 实验配置详细规划（E2–E5）—— ⚠️ 部分废弃

> **状态：起点路线已被 [BASE_SFT_ROADMAP.md](BASE_SFT_ROADMAP.md) 取代，但大部分内容仍有效。**
>
> | 本文档章节 | 状态 |
> |---|---|
> | §0 E1 冒烟产出（timing、thinking 坑） | ✅ 有效，新路线继承 |
> | §1 统一基线 | ⚠️ 参数值有效，但**起点模型从 Qwen3-1.7B(instruct) 换成 Base+SFT ckpt** |
> | §2 实验矩阵 | ⚠️ E2/E3 设计有效但起点变更；**E4 已被 C4 证伪**（见文内标注） |
> | §3 评测协议 | ✅ **完全有效**，新路线直接引用 |
> | §4 监控阈值与失败预案 | ✅ **完全有效** |
> | §5 checkpoint 与复现 | ✅ **完全有效** |
>
> **废弃原因**：C4 实测 `pg_clipfrac` 恒在 0.1% 量级，clip 家族在 ratio≈1 时数学上退化为
> 同一个 REINFORCE；且 instruct 起点提升空间有限（MATH500 L5 已达 44.5%），
> 缺失 `Base → SFT → RL` 的完整链路经验。详见 `BASE_SFT_ROADMAP.md` §0 与 §8。
>
> 依据：`docs/PASS_RATE_METHODOLOGY.md` §6.3（选型）+ E1 冒烟实测 timing
> 上游：`RL_POSTTRAIN_PLAN.md`
> 日期：2026-08-07（2026-08-07 标注部分废弃）

---

## 0. E1 冒烟的两个产出

### 0.1 timing 分解（thinking 模式，`max_response_length=6144`，5 步实测）

| 阶段 | 耗时 | 占比 |
|---|---|---|
| `timing_s/gen` | 520 s | **64%** |
| `timing_s/update_actor` | 192 s | 24% |
| `timing_s/old_log_prob` | 50 s | 6% |
| `timing_s/ref` | 50 s | 6% |
| `timing_s/update_weights` | 2.9 s | 0.4% |
| `timing_s/adv` | 0.02 s | ~0% |
| **`timing_s/step`** | **816 s** | |

**生成占 64%**，这决定了后续所有优化和资源分配的方向：省时间要从生成侧下手，
训练侧（`update_actor`）和权重同步（2.9 s，PHB 无 NVLink 也没成为瓶颈）都不是问题。

### 0.2 发现的配置错误：thinking 模式与测量口径不一致

`verl` 的 `data.apply_chat_template_kwargs` 默认为 `{}`，不传 `enable_thinking`；
Qwen3 的 chat template **默认开启思考模式**。
而 `PASS_RATE_METHODOLOGY.md` 的全部测量都显式用了 `enable_thinking=False`。
**两者跑在不同模式下，导致基于测量定的 `max_response_length=6144` 严重不足：**

| | pass rate 测量（非思考） | E1 训练（思考，实测） |
|---|---|---|
| response 平均长度 | 1656 | **5237** |
| 6144 下截断率 | 0.8% | **49.9% → 61.5%（还在涨）** |

截断响应拿 0 分，等价于告诉模型"没写完 = 答错"，reward 被"能否写完"主导而非"解得对不对"。

**决策：全部实验统一用 `enable_thinking=False`**，即：

```bash
+data.apply_chat_template_kwargs.enable_thinking=False
```

理由：
1. **与选型依据一致**。`eff@16 = 66.7%`、`pass@1 = 46.0%`、格式损失 0.4% 全部是非思考口径测的。
   改用思考模式，这些数字连同整个选型逻辑都要推翻重来。
2. **3.1x 加速**（见下表），是能否跑完 8+ 个算法变体的关键。
3. **RL 头顶空间更大**。思考模式下 Qwen3-1.7B 分数更高、更接近饱和。

| 阶段 | 思考（实测） | 非思考（外推） |
|---|---|---|
| gen | 520 s | 164 s |
| update_actor | 192 s | 61 s |
| ref + old_log_prob | 100 s | 32 s |
| **单步** | **816 s** | **实测 211 s**（20 步均值，早期 158s 后期 229s） |
| 18 步 / epoch | 3.9 h | **1.1 h** |

> ~~外推按长度比 0.32 线性缩放~~ → **已由 E1b 20 步实测替换**。注意步时随训练**漂移**：
> step 1-10 为 158-184s，step 11-20 升至 206-229s，因为 response 长度 20 步涨了 36%。
> **按 250 s/步做预算**（长度还在涨）。

### 0.3 其余健康指标（E1 前 5 步）

| 指标 | 实测 | 判断 |
|---|---|---|
| `critic/rewards/mean` | 0.56 → 0.45（噪声） | 5 步太短，无法判断趋势 |
| `actor/entropy` | 0.2295 → 0.2291 | ✅ 稳定，无熵坍塌 |
| `actor/grad_norm` | 0.095 → 0.085 | 正常 |
| `actor/pg_clipfrac` | **0.13%** | ⚠️ 远低于健康区间 5-20%，策略几乎没动 |
| `actor/ppo_kl` | ~1e-5 | 近乎完全 on-policy |
| `val MATH-500 mean@4` | 71.4% → 73.0% | 与非思考口径实测（各档均值 73.1%）吻合 |
| `generate_sequences` max/mean/min | 520/300/30 s | ⚠️ **长尾拖累 17x** |

两个需要处理的：

- **`pg_clipfrac` 0.13% 过低**：~~归因为每批只做 2 次梯度更新~~ → **E1b 已证伪**：
  改成 `ppo_mini_batch_size=32`（4 次更新）后 clipfrac 反而是 0.09-0.14%，纹丝不动。
  真实原因是策略移动幅度太小（`lr=1e-6`、`grad_norm≈0.18`、`ppo_kl~1e-5`）。
  → 交由 **C4** 用 32/16/8 三档实测定夺，见 `EXPERIMENT_LOG.md`。
- **生成长尾 17x**：最慢的 worker 每次都是撞上 `max_response_length` 上限的序列
  （`slowest/response_length` 恒为 6144）。非思考模式下长度分布收窄，此问题会大幅缓解；
  若仍严重，再考虑 partial rollout。

---

## 1. 统一基线（所有实验必须一致，否则不可比）

```bash
模型          ${MODEL_DIR}/Qwen3-1.7B
训练集        ${DATA_DIR}/math/train_L5.parquet      2304 题
评测集        ${DATA_DIR}/math500/test.parquet        500 题
seed          1                                                 固定
思考模式      enable_thinking=False                             ★ 全局统一
train_batch_size        128        →  18 步 / epoch
ppo_mini_batch_size      32        →  4 次更新/批。C4 实测 32/16/8 对 clipfrac 无实质影响，取官方主流值
rollout.n                16        eff@16 66.7% vs eff@8 55.7%
max_prompt_length      1024        实测 p_max = 885
max_response_length    8192        C2 定 6144；E1b 实测训练中长度 +36%、截断涨 7 倍，需留余量
temperature             1.0        训练与评测一致
lr                     1e-6
total_training_steps    待 C5 定    当前 100 是拍的；用 E2 GRPO 基线跑 250 步找 val 平台期
test_freq                10
save_freq                50
```

硬件侧（依据 `RL_POSTTRAIN_PLAN.md` §1.3，PHB 无 NVLink）：

```bash
actor.strategy=fsdp2
rollout.tensor_model_parallel_size=1
rollout.gpu_memory_utilization=0.5   # C3 实测：0.5-0.9 差异 5.4% 在噪声内，取最大安全边际
actor.use_dynamic_bsz=True
actor.ppo_max_token_len_per_gpu=24576
fsdp_config.param_offload=False     # ref 除外
```

**变量只允许出现在算法维度**（`adv_estimator` / `policy_loss.loss_mode` /
clip 参数 / `filter_groups`）。任何其他改动都要在下表登记，否则该 run 作废。

---

## 2. 实验矩阵

单 run = 100 步 × ~250 s ≈ **7 h**（8 卡）。E1b 实测 20 步均值 211s 且随长度增长上漂。

### E2 — PPO vs GRPO（2 run，~17 h）

| run | `adv_estimator` | 额外配置 | 预计 |
|---|---|---|---|
| `e2_grpo` | `grpo` | 基线，`use_kl_loss=True kl_loss_coef=0.001` | 7.2 h |
| `e2_ppo` | `gae` | `critic.enable=True` `trainer.critic_warmup=10` | ~10 h（多一个 critic 前反向） |

**观察重点**：把 `critic_warmup` 设 0 再跑 10 步，看策略是否被随机初始化 value head
产生的噪声 advantage 带偏。这是理解 critic 作用最直接的证据。

### E3 — DAPO 四板斧增量消融（4 新 run，~29 h）

以 `e2_grpo` 为基线逐项叠加：

| run | 增量 | 配置 |
|---|---|---|
| `e3_dapo_a_nokl` | ① 去 KL | `actor.use_kl_loss=False` `algorithm.use_kl_in_reward=False` |
| `e3_dapo_ab_cliphigh` | + ② Clip-Higher | `clip_ratio_low=0.2 clip_ratio_high=0.28` |
| `e3_dapo_abc_dynsample` | + ③ 动态采样 | `algorithm.filter_groups.enable=True metric=acc max_num_gen_batches=10` |
| `e3_dapo_abcd_tokenmean` | + ④ token 级 loss | `actor.loss_agg_mode=token-mean`（v0.8.0 已是默认，此 run 用于确认） |

> ③ 动态采样会让每步实际生成量上升（丢弃零梯度组后补采），预计单步 +30~50%。

### E4 — ⚠️ 原设计（IS 家族对照）已被 C4 证伪，待重新选型

~~原计划：`e4_gspo` / `e4_cispo` / `e4_gmpo`，全部 `adv_estimator=grpo` 只换 `loss_mode`。~~

**C4 实测**：`pg_clipfrac` 恒在 0.1% 量级，`ppo_kl` ±2e-5，`ppo_mini_batch_size`
从比值 2 调到 8 完全推不动。在 ratio ≈ 1 的近 on-policy 区间，IS 家族**在数学上退化为同一个东西**：

| 方法 | ratio≈1 时的形式 |
|---|---|
| vanilla PPO | `ratio × A` → `A × ∇log π` = REINFORCE |
| CISPO | `sg(clip(ratio)) × A × log π`，`clip(1)=1` → 同上 |
| GMPO | 几何平均 ratio ≈ 1 → 同上 |
| GSPO | 序列级 ratio ≈ 1，各 token 等权 → 同上 |
| clip-higher（E3 的 ②） | 只影响 ratio>1.2 的 token（占 0.1%）→ 差异不可见 |

按原设计跑会得到四条重合曲线，花 21 GPU-小时验证「它们相等」。

**候选方案**（详见 `EXPERIMENT_LOG.md` C4）

| 方案 | 做法 |
|---|---|
| A. lr 探针（→ C6） | 探 3e-6 / 1e-5，找 clipfrac 进 5-20% 的值；成功则 IS 家族可作 E6 |
| B. 加 `ppo_epochs` | 2 或 4（经典 PPO 用 4-10） |
| **C. 换对照对象（倾向）** | 改比**优势估计器**：`grpo` / `rloo` / `opo` / `optimal_token_baseline` / `reinforce_plus_plus`。这些改的是 advantage 计算，ratio≈1 时依然各不相同；且 verl 在该维度支持最全（14 种） |

> **同时影响 E3 的 ② Clip-Higher**：在 clipfrac 0.1% 下该增量同样不可见。
> E3 的 ①去KL / ③动态采样 / ④token-mean 不受影响（都不依赖 clip 触发）。

### E5 — 冷启动消融（4 臂 + SFT，~35 h）

| 臂 | 起点 | 说明 |
|---|---|---|
| A | `Qwen3-1.7B-Base` | Zero-RL 基线。实测 pass@1 3.0%、截断 1.7%、不产 EOS |
| B | Base + 2k 条长 CoT SFT | 轻量冷启动 |
| C | Base + 20k 条 SFT | 重度冷启动（预期：SFT 分更高但 RL 涨幅更小） |
| D | `Qwen3-1.7B` | 官方 instruct 起点 = `e2_grpo` |

记录：RL step 0 初始 reward、**涨幅**（终点−起点）、`actor/entropy` 起始值与衰减速度、
最终 MATH500 分档成绩。预期结论：**冷启动数据量与 RL 涨幅呈倒 U 型**。

### 预算汇总

| 阶段 | run 数 | GPU 小时（8 卡，按 250 s/步 × 100 步 = 7 h/run） |
|---|---|---|
| E2 | 2 | 17 h（PPO 多一个 critic，约 10 h） |
| E3 | 4 | 30 h（③ 动态采样补采会再慢 30-50%） |
| E4 | 3 | 21 h |
| E5 | 4 + SFT | 30 h |
| **合计** | **13** | **≈ 98 h ≈ 4 天连续运行** |

> 早期基于 158 s/步估的 57 h 偏乐观——E1b 实测步时随长度增长从 158s 漂到 229s。
> 若 C3 的 `gpu_memory_utilization` 调优有收益，可再下修。

**加速选项**：1.7B 模型在 4 卡上完全跑得动，可同时跑 2 个 run（各 4 卡）。
`train_batch_size` / `ppo_mini_batch_size` 是全局量，结果与 8 卡完全一致，**只影响速度不影响可比性**。
墙钟时间可压到 ~2.5 天。

---

## 3. 评测协议

### 3.1 必须按难度分档报

MATH500 对 Qwen3-1.7B 的分档起点（实测，非思考）：

| 档 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| pass@1 | **94.1%** | 79.2% | 76.1% | 71.7% | **44.5%** |
| 头顶空间 | 6% | 21% | 24% | 28% | **55%** |

**L1 已饱和（94.1%），混进总分会稀释掉 L4-L5 的真实提升。**
主指标定为 **MATH500 L4+L5 的 `mean@4`**，总分只作参考。

### 3.2 评测参数

```bash
rollout.val_kwargs.n=4          # mean@4，兼顾方差与成本
rollout.val_kwargs.temperature=1.0    # 与训练一致
rollout.val_kwargs.do_sample=True
test_freq=10                    # 每 10 步评一次，100 步共 10 个点
```

verl 会同时给出 `mean@4 / best@4 / worst@4 / std@4`。
**报告时用 `mean@4`**；`best@4` 是 pass@4 语义，会掩盖策略退化。

### 3.3 跨 run 对比

wandb 命名规范：

```
<阶段>_<算法>[_<变体>]        例：e2_grpo  e3_dapo_ab_cliphigh  e4_gspo
group  = 阶段（e2 / e3 / e4 / e5）
tags   = [qwen3-1.7b, math-l5, nothink, n16]
```

`WANDB_PROJECT=verl_rl_posttrain`，entity 为个人账号（已隐去）。
配置见 `scripts/_common_env.sh`（已配好自动 online/offline 降级）。

---

## 4. 监控阈值与失败预案

| 指标 | 健康区间 | 异常 | 处理 |
|---|---|---|---|
| **`val .../acc/mean@4`** | 缓慢上升（主判据） | 连续 30 步不涨 | 检查数据难度、lr、clipfrac |
| `critic/rewards/mean` | 噪声波动即可 | — | ⚠️ **不要当学习判据**：E1b 中 val 涨 4.55 点而 train reward 无趋势，因每步抽不同的 128 题 |
| `actor/entropy` | 缓慢下降 | **骤降 >50% 或 <0.05** | 熵坍塌 → 上 clip-higher 或 `kl_cov` |
| `actor/pg_clipfrac` | 本配置下**恒为 0.1% 量级** | >40% 步子过大 | ⚠️ C4 证明 `ppo_mini_batch_size` 推不动它；<1% **不代表没在学**（E1b val 涨 4.55 点） |
| `actor/ppo_kl` | 小且平稳 | 尖峰 | off-policy 过重，减 `ppo_epochs` |
| `response_length/clip_ratio` | **<5%** | >10% | **截断污染 reward**，加大 `max_response_length` |
| `response_length/mean` | 平稳或缓增 | 逼近上限 | 同上；若同时 reward 不涨 = reward hacking |
| `actor/grad_norm` | 平稳 | 尖峰 / NaN | 降 lr，查数据 |
| `generate_sequences` max/mean | <3x | >5x | 长尾拖累，考虑 partial rollout |

> `response_length/clip_ratio` 是 E1 唯一真正暴雷的指标（61.5%），**每个 run 开跑后
> 10 分钟必须先看这一项**，不合格立刻停，别浪费 7 小时。

### 常见故障

| 症状 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: numpy` | `nohup bash` 不继承 conda 环境 | 用 `scripts/_common_env.sh` 里的 `$PY` 绝对路径 |
| kill 后显存不释放 | vLLM EngineCore 子进程成孤儿 | `nvidia-smi --query-compute-apps=pid --format=csv,noheader \| xargs -r kill -9` |
| `pkill -f xxx.py` 杀掉自己 | pkill 匹配到自身命令行 | 用 `[x]xx.py` 方括号技巧或按 PID kill |
| 冷启动加载慢（65 s / 3.2 GB） | `/data1` 是 NAS，46 MB/s | `warm_cache` 预热页缓存（11 GB/s） |

---

## 5. Checkpoint 与复现

```bash
trainer.default_local_dir=${CKPT_DIR}/<run_name>    # 统一存储；项目不再向 /data2 写入
trainer.save_freq=50                                   # 100 步存 2 个点 + 末尾
```

> 2026-08-26 起项目统一使用 `${CKPT_DIR}/`，不再向 `/data2` 写入。
> 1.7B 含优化器状态约 20 GB/ckpt，13 个 run × 2 ckpt 约 520 GB；写入 NAS 较慢，但优先保证路径统一和数据集中。

复现三件套，每个 run 必须留存：
1. 启动脚本副本（`scripts/` 下带 run 名的 `.sh`）
2. verl 解析后的完整配置（log 开头的 config dump）
3. `git rev-parse HEAD`（verl-v080 worktree 的 commit）

---

## 6. 下一步

1. **停掉当前 E1**（thinking 模式，配置已知错误，继续跑没有价值）
2. 用 `enable_thinking=False` + `ppo_mini_batch_size=32` 重跑 E1，20 步即可，
   目的是**回填真实 timing**（本文档 §0.2 的非思考数字是外推值）
3. 确认 `response_length/clip_ratio < 5%`、`pg_clipfrac` 进入 5-20%
4. 按 §2 矩阵依次启动 E2 → E3 → E4 → E5
