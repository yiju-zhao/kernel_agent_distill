# Dynamic Distillation 实验方案

用 Opus 4.7 作为"老师"动态辅助 8B（Dr.Kernel-RL）的训练 / 修订过程，比静态 SFT 蒸馏更精准地把 expert capability 注入小模型。

---

## 背景与动机

**问题**：8B 模型在 KernelGYM 上的能力上限由其 size + RL signal 决定。某些复杂 kernel 8B 反复学不会，RL 只能在 explore 时偶然撞到，效率低。

**naive 方案（之前讨论过）**：用 Opus 一次性生成大量训练数据 → SFT 蒸馏给 8B。问题：
- 90% 的样本 8B 本来就能搞定，Opus 解是浪费
- SFT 会冲掉 RL 学到的 perf instinct（灾难遗忘）
- Opus 的 high-level 风格 8B 可能模仿不来

**Dynamic distillation 的核心 idea**：**只在 8B 真正失败时调 Opus，按需注入**。把 expert query 当成"自适应 curriculum"，预算花在刀刃上。

在 RL/imitation 文献里这条线叫 **DAgger-style imitation** / **adaptive expert distillation** / **apprenticeship learning with oracle queries**。

---

## 总览：4 个工作阶段

```
Stage 0: Mini-probe (1-2 天, $200)
   ↓ 验证 Opus 在 8B fail case 上能否 rescue
   ↓
Stage V2: Online hint injection (2-3 周, $5K-10K)
   ↓ 在 RL multi-turn rollout 里, fail 时调 Opus inject hint
   ↓
Stage V3: Opus 作为 8B 可主动调用的 tool (额外 2-3 周)
   ↓ 给 8B <ask_teacher> special token, 自己决定何时 query
   ↓
Stage V4: Curriculum ramp-down (1-2 周)
        训练初期 Opus help 频繁, 后期减少, 同时蒸馏 hint generator
```

每个 stage 是后续的前提。Stage 0 是 go/no-go gate。

---

## Stage 0 — Mini-probe（**先做这个**）

### 目的

在 1-2 天内 / $200 内回答 4 个问题：
1. Opus 能不能 rescue 8B 当前失败的 sample？（correctness rate）
2. Opus 的 rescue 解快不快？（Fast@1 ≥1.0x rate, mean speedup）
3. Opus 写出的代码 8B 模仿得来吗？（visual style diff）
4. 不同类型 failure（compile error / perf failure / hard problem）的 rescue 率有差异吗？

### 为什么必须先做 Stage 0

跳过的下行风险：
- Opus 在 hard case 上正确率 < 50% → 一半 Opus call 是垃圾 hint，污染 RL signal
- Opus 风格全用 cuBLAS fallback → 8B 学不来，蒸馏把 8B 也变成 fallback machine
- Opus 不比 8B 快太多 → 蒸馏没目标可学
- 任意一个失败模式都让 V2/V3 的 1-2 周工程白干

Mini-probe 的下行成本：1-2 天 + $200。**任何 sane 的项目管理都该先付这个。**

### 样本选择（20 个 fail case，分层）

```bash
# 从训练日志挖
grep "correctness': False" logs/drkernel_baseline_ncu_rl/*.log | head -N
# 回查对应 prompt + 8B failed attempt + KernelGYM error
```

分层：
- 7 个 turn-0 失败的（最常见 failure mode：编译 / 正确性挂）
- 7 个 turn-0 correct 但 Fast@1 < 1.0x 的（perf failure）
- 6 个 hard problems（连续多个 step 8B 都没解决的）

### Probe 执行

每个 case 喂给 Opus 4.7 的 prompt：
```
原 problem statement (from val_records_enriched.jsonl 同源)
+ 8B 的失败 attempt (turn0_code 或 turn1_code)
+ KernelGYM 的 error message / speedup result
+ NCU profile (如果 turn-0 correct)
+ 任务：诊断 + 修一版

约束: 必须用 custom Triton kernel, 不能直接 fallback PyTorch
       除非问题本身就该 fallback (e.g. cuDNN 已 optimal 的 conv)
```

Opus 在 Claude Code agent 下跑，**允许多轮 compile + test 迭代**（每个 case 5-10 turn 上限）。

最后产出：20 个 (problem, opus_fixed_kernel, opus_cot) trace。

### 评估（跑 KernelGYM 验证）

把 20 个 Opus 修出来的 kernel 用 KernelGYM `/evaluate` 跑一遍，记录：

| Metric | 目标 |
|---|---|
| Opus rescue 后 correctness rate | ≥ 70% |
| 这些 correct kernel 的 Fast@1 ≥1.0x 占比 | ≥ 60% |
| Fast@1 mean | > 8B 的 turn-0 mean (~1.16) |
| 风格 diff（手 review 5 个 sample） | 8B 风格可模仿 |

### Decision tree

```
correctness ≥ 70% AND Fast@1 ≥1.0x rate ≥ 60% AND 风格可模仿
    → GO. 进 Stage V2 (online hint injection)

correctness ≥ 70% BUT Fast@1 < 40%
    → Opus 强 correctness 弱 perf. 改走 "hint distill correctness only" 路线,
      perf 仍交给 RL explore. V2 还做, 但只在 correctness 失败时调 Opus.

correctness < 50%
    → Opus 在 hard case 上跟 8B 差不多. ABORT 这条路.
      回去做 NCU 字段级实验.

风格差异巨大 (Opus 全用 fallback / cuBLAS)
    → 先调 Opus prompt (要求 custom Triton kernel),
      再 redo mini-probe.
```

### 成本与时间

- 数据收集脚本：4-6 小时
- 20 × Opus call (with agent loop ~10K out tokens): ≈ $150-200
- KernelGYM 评估：2 小时
- 分析 + 决策：半天
- **总：1-2 天 + $200**

### 复用价值

即使最后 abort，这 20 个 trace **仍是**：
- 静态蒸馏候选 corpus 的种子
- V2 prompt 设计的 qualitative 参考
- 给团队 review "Opus 怎么解 GPU kernel" 的具体例子

零工作真正"扔掉"。

---

## Stage V2 — Online hint injection during multi-turn rollout

**Stage 0 通过后进入此阶段。**

### 设计

在 8B 的 multi-turn rollout 里，turn-0 失败时（correctness=false OR Fast@1 < threshold），不止 inject KernelGYM error 反馈，**也 inject Opus 的 hint**。8B 在 turn-1 把 hint + error 一起 incorporate。RL reward 跟现在一样基于 final speedup。

```
turn 0: 8B 生成 kernel attempt
   ↓
KernelGYM eval → correctness=false (或 speedup<threshold)
   ↓
[NEW] 调 Opus, prompt 形如:
     "8B 在这个 problem 上写了下面这段代码, 失败了, error 是 X.
      简短分析失败原因, 给出 2-3 个具体修改建议(不要直接给完整代码)."
   ↓
turn-1 user prompt = original_feedback + opus_hint_block
   ↓
8B 用增强 prompt 生成 turn-1
   ↓
KernelGYM eval → final reward → RL signal
```

### 关键设计决策

**1. Hint 形式**（决定 Opus call cost + 蒸馏效果）

| 形式 | 优点 | 缺点 |
|---|---|---|
| 完整 fixed code | 信号最强 | 8B 会照抄, distribution 大幅偏移 |
| 诊断 + 2-3 句 advice | 8B 仍需自己想 | 信号较弱, 需多 turn |
| Socratic 问题 ("你的 reduction 处理了 last-thread mask 吗?") | 最自然, 鼓励推理 | 8B 可能不会 follow up |

推荐：**诊断 + advice**（中间路线），Stage 0 mini-probe 的实际 trace 决定确切模板。

**2. 触发条件**

| 触发器 | 调用频率 | 风险 |
|---|---|---|
| correctness=false | 高（~30-40% rollout） | 高 cost, 但保证 Opus call 都在 "8B 卡住" 时 |
| Fast@1 < 1.0x | 中（额外 ~10-20%） | Cost 翻倍, 但能覆盖 perf failure |
| 8B 自己 explicit ask | 低（？） | V3 才能做, 这里先不开 |

V2 起步：只在 `correctness=false` 时触发。

**3. RL signal handling**

⚠️ **Opus hint 不能进 reward path**，否则 8B 会学会"故意失败"以触发 Opus 救援。Opus 只 inject 到 turn-1 的 **observation**（user prompt），reward 仍由 KernelGYM 给出。

**4. Opus call rate limit**

防止 cost runaway：
- Per-problem hard cap: 最多调 Opus 3 次/problem/training epoch（同一 problem 第 4+ 次失败不再调）
- Per-epoch budget: e.g. $200/epoch hard limit
- Cache：同 problem + 同失败 mode 的 hint 缓存复用

### 工程实施

涉及的文件：
- `drkernel/kernel/workers/reward_manager/kernel_async.py` — 在 `_process_single_turn` 加 Opus call branch
- `drkernel/kernel/rewards/kernel_reward.py` — 通过新参数 `enable_opus_hint`
- 新文件 `drkernel/kernel/rewards/opus_teacher.py` — Anthropic SDK 封装, prompt 模板, retry, cache
- 配置：在 RL launcher 加 `--enable_opus_hint` 和 budget flag

预估工程量：**~1 周代码 + 1 周调试**

### 蒸馏路径

V2 阶段产出 (problem, 8B_attempt_with_opus_hint, KernelGYM_result) trace。**RL 自然会把 hint-augmented behavior 训练进 8B**（因为含 hint 的 trajectory 是 RL 的 observation 一部分）。

但 deploy 时 Opus 不在，怎么让 8B 在 inference 时不卡？两个 option：
- (a) Deploy 时让 8B 在 inference 也调 Opus（cost 永久 attached）
- (b) Stage V4 ramp down — 训练后期不给 Opus hint, 强制 8B 内化

(b) 是真正的 distill。(a) 是 "Opus-augmented inference"，价值不同。

### 评估

| Metric | 与 V2-disabled 训练对比 |
|---|---|
| Final 模型 Fast@1 | Δ ≥ +3pp 算成功 |
| Hard problem (current 8B fail rate >50%) 上的 Fast@1 | Δ ≥ +10pp |
| Inference 时 Opus call rate（V4 阶段衡量） | 应 ramp down 到 < 5% |
| Total Opus cost | < $10K for full RL retrain |

### 风险

| 风险 | 缓解 |
|---|---|
| Reward hacking ("故意失败") | Opus hint 不进 reward path |
| Distribution shift (hint-augmented trajectories vs deploy without hint) | V4 ramp-down |
| Cost runaway | Hard budget cap + per-problem rate limit + caching |
| Opus down / slow | Graceful fallback to "no hint" turn-1 |

---

## Stage V3 — Opus 作为 8B 可主动调用的 tool

**V2 工作后再做此阶段。**

### 设计差异

V2 是**系统帮 8B 调 Opus**（基于 KernelGYM 反馈触发），V3 是**8B 自己决定何时调**：

```
给 8B 一个 special token: <ask_teacher>question</ask_teacher>
8B 在任何 turn 都可以输出这个 token
系统拦截, 调 Opus 回答, 把 <teacher_response>...</teacher_response> 注入回 context
8B 看到 response 后继续 generate
```

### 为什么 V3 比 V2 强（如果工作）

- **元 skill**: 8B 学会"何时需要外部帮助"。这个 skill 迁移到 inference 时 8B 知道在 deploy 环境（无 Opus）该额外谨慎
- **更精细**: V2 在固定触发条件调 Opus（粗粒度），V3 让 8B 自己 query（细粒度，只问真正不懂的点）
- **更对齐 production 实践**: 实际部署的 GPU kernel 工具链就是有 search engine / docs / human assistance 这些"工具"，V3 让 8B 学会用工具

### 关键技术挑战

**1. RL signal 设计**

V3 最大风险：8B 学会"每个 problem 都先 ask teacher"。Reward 必须 penalize Opus call：
```
reward = KernelGYM_speedup - α × n_opus_calls
```
α 调成 "调一次 Opus 大约抵消 0.05x speedup"。这样 8B 只在真正卡时才调。

**2. 训练初期的 cold-start**

初期 8B 不会用 `<ask_teacher>` token。需要 supervised phase：
- 用 V2 收集的 (8B fail → Opus hint helps) trajectory
- 转写成 `<ask_teacher>...</ask_teacher><teacher_response>...</teacher_response>` 格式
- SFT 几百步，让 8B 习得 "fail → ask" pattern
- 然后转 RL

**3. Tool output 长度**

Opus response 可能很长（CoT + code）。8B 的 context 撑不住每个 problem 都 inject 5K token tool response。
- 解决：tool output 也要 truncate / summarize (e.g. 限制 1K token)

### 工程实施

- 修改 vLLM rollout: 拦截 `<ask_teacher>` token，pause generation, call Opus, inject response, resume
- 8B tokenizer 需要 special token (Qwen3 已有 special token 机制)
- 给 reward function 加 Opus call counting

预估工程量：**~2-3 周**

---

## Stage V4 — Curriculum hint distillation

**V2 / V3 工作后的收尾阶段。**

### 目的

让 deploy 时 Opus 不在场。把 V2/V3 学到的 hint-augmented capability **真正蒸馏进 8B 自身**。

### 设计

训练 epoch ramp 表：

| Epoch | Opus hint 触发率 | Hint generator |
|---|---|---|
| 1-20 | 100%（每次 fail 都调） | Opus 直接 |
| 21-40 | 80% | Opus 直接 |
| 41-60 | 50% | 50% Opus, 50% 内部 hint generator (8B 自己) |
| 61-80 | 20% | 80% 内部, 20% Opus |
| 81-100 | 5% | 99% 内部, 1% Opus (sanity check) |
| Deploy | 0% | 内部 (但 token 上 hint 内容由 8B 自己生成) |

**内部 hint generator**：从 V2/V3 数据训练一个 small head（或就是 8B 自身），在 fail 时生成 hint 给自己看。这是 self-distillation 的一种形式。

### 评估

| Stage | Pass condition |
|---|---|
| Epoch 60 时 | Hint quality (用 Opus 评分) 与 Opus 原始 hint 差距 < 20% |
| Epoch 100 时 | 完全 internal hint 训练的 8B 在 val 集上 Fast@1 vs Opus-augmented 训练 ≤ -3pp |
| Deploy 时 | Inference 时不调 Opus, Fast@1 vs current 8B baseline ≥ +5pp |

### 风险

- Internal hint generator 跟不上 → ramp 太快导致 capability 流失
- 缓解：每 ramp step 跑 val 评估，若 Fast@1 下降 ≥3pp 就暂停 ramp

---

## 整体 timeline 与 budget

| Stage | Wall-clock | LLM cost | GPU cost | Engineering |
|---|---|---|---|---|
| 0 Mini-probe | 1-2 天 | $200 | 0 | 1 人天 |
| V2 Online hint | 2-3 周 | $5K-10K | 重训 8B (~10-15 天 GPU) | 1 人 × 2 周 |
| V3 Tool calling | 额外 2-3 周 | $3K-5K | 增量 fine-tune (~3-5 天) | 1 人 × 2 周 |
| V4 Ramp down | 1-2 周 | $1K-2K | 增量 fine-tune (~3-5 天) | 1 人 × 1 周 |

**走完整条 V2→V3→V4 路径：约 2-3 月，~$15-20K LLM，~20 GPU 天。**

更现实的 staged commitment：
- **Phase 1 (确定要做)**：Stage 0 + Stage V2 → 第一个 milestone，Fast@1 是否真的 +3pp+
- **Phase 2 (V2 work 后 GO/NO-GO)**：V3 + V4

---

## 与其他实验线的关系

- **NCU 实验 1-4**（在 `next_experiments.md`）：完全 **并行**，不冲突。NCU 实验测的是"NCU prompt 本身有没有用"，dynamic distill 测的是"Opus 老师有没有用"。两条线得出的结论可以合起来设计 production 部署。
- **静态 SFT 蒸馏**：被 dynamic 路线取代，不再单独做。但 Stage 0 / V2 的 trace 副产品仍可用作 SFT corpus。
- **No-NCU baseline retrain**：跟本文档无关，且现阶段不做（36 天训练成本太高）。

---

## 立即可执行的 next action

只有一个：**Stage 0 mini-probe 第 1 步 — 从 `logs/drkernel_baseline_ncu_rl/*.log` 挖 20 个 fail case 出来**。

执行命令骨架：
```bash
# 1. 找 correctness=false 的 task_id
grep -h "'correctness': False" \
    /home/ubuntu/z84318463/logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log \
    | grep -oP "'task_id': '[^']+'" | sort -u | head -200

# 2. 回查每个 task_id 的:
#    - original problem statement (training parquet 里)
#    - 8B failed attempt (decode response_ids from log)
#    - KernelGYM error message (Env Result 里)

# 3. 分层抽 20 个: 7 个 turn-0 fail / 7 个 perf fail / 6 个 hard
```

需要写一个 ~100 行 Python 脚本完成抽样 + 数据 dump，输出格式：JSONL，每行一个 case，含 problem + 8B_attempt + error_message + ground_truth metadata。

要不要现在写这个 sampler 脚本？写完就可以直接发给 Opus 4.7 跑 mini-probe。
