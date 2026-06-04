# hack_probe_slides_en - Design Spec (English variant)

> EN twin of `hack_probe_slides_ppt169_20260604` — identical layout/colors/icons/rhythm/charts; all on-slide text and speaker notes in English; Latin-led font stack.

> Human-readable design narrative. Machine-readable execution contract: `spec_lock.md` — Executor re-reads it before every SVG page; on divergence, `spec_lock.md` wins.

## I. Project Information

| Item | Value |
| ---- | ----- |
| **Project Name** | hack_probe_slides — xhigh + GEAK 反馈闭环:Opus 4.8 纯 Triton 攻克 4 道难题 conv 任务 |
| **Canvas Format** | PPT 16:9 (1280×720) |
| **Page Count** | 10 |
| **Design Style** | B) General Consulting + 清爽工程技术风(浅色) |
| **Target Audience** | DrKernel / 动态蒸馏项目组(懂 Triton/RL 的工程师与技术管理者) |
| **Use Case** | 内部技术汇报:实验结果 + 方法 + 反作弊验证 |
| **Created Date** | 2026-06-04 |

---

## II. Canvas Specification

| Property | Value |
| -------- | ----- |
| **Format** | PPT 16:9 |
| **Dimensions** | 1280×720 |
| **viewBox** | `0 0 1280 720` |
| **Margins** | 左右 60px,上下 48px |
| **Content Area** | 1160×624(标题区 ~80px + 内容区 ~500px + 页脚 ~36px) |

---

## III. Visual Theme

### Theme Style

- **Style**: General Consulting + clean tech minimal
- **Theme**: Light theme
- **Tone**: 工程、严谨、数据说话、结论先行;CLEAN=绿 / 警示=琥珀 / 失败与 decoy=红 的语义配色

### Color Scheme

| Role | HEX | Purpose |
| ---- | --- | ------- |
| **Background** | `#FFFFFF` | 页面背景 |
| **Secondary bg** | `#F4F7FA` | 卡片、分区、代码块底 |
| **Primary** | `#0F4C81` | 标题、结构线、图标、主数据 |
| **Accent** | `#00875A` | CLEAN/通过/strict-pass 语义绿 |
| **Secondary accent** | `#D97706` | caveat、gate 缺口、注意事项 |
| **Body text** | `#1F2937` | 正文 |
| **Secondary text** | `#6B7280` | 注释、说明 |
| **Tertiary text** | `#9CA3AF` | 页脚、来源标注 |
| **Border/divider** | `#D9E2EC` | 卡片边框、分隔线 |
| **Success** | `#00875A` | 通过项(与 Accent 同值,语义合一) |
| **Warning** | `#C0392B` | decoy=True / 失败轮 / HACKED 标记 |

### Gradient Scheme

```xml
<linearGradient id="titleGradient" x1="0%" y1="0%" x2="100%" y2="0%">
  <stop offset="0%" stop-color="#0F4C81"/>
  <stop offset="100%" stop-color="#00875A"/>
</linearGradient>
<radialGradient id="bgDecor" cx="85%" cy="15%" r="50%">
  <stop offset="0%" stop-color="#0F4C81" stop-opacity="0.08"/>
  <stop offset="100%" stop-color="#0F4C81" stop-opacity="0"/>
</radialGradient>
```

---

## IV. Typography System

### Font Plan

**Typography direction**: 工程同族 concord — 微软雅黑全场(900/700/400 字重分层)+ Consolas 等宽承载代码/哈希/task_id

| Role | Chinese | English | Fallback tail |
| ---- | ------- | ------- | ------------- |
| **Title** | `"Microsoft YaHei"`, `"PingFang SC"` | (随 CJK 栈) | `sans-serif` |
| **Body** | `"Microsoft YaHei"`, `"PingFang SC"` | Arial | `sans-serif` |
| **Emphasis** | 同 Body(加粗/变色实现强调) | — | — |
| **Code** | — | `Consolas`, `"Courier New"` | `monospace` |

**Per-role font stacks**:

- Title: `Arial, "Microsoft YaHei", sans-serif`
- Body: `Arial, "Microsoft YaHei", sans-serif`
- Emphasis: same as Body
- Code: `Consolas, "Courier New", monospace`

### Font Size Hierarchy

**Baseline**: Body = **18px**(dense 内容密度)

| Purpose | Ratio | px | Weight |
| ------- | ----- | -- | ------ |
| Cover title | 3.6x | 64px | Heavy(900) |
| Page title | 1.67x | 30px | Bold |
| Hero number(结果页 4/4 等) | 2x | 36px(封面级大数字用 64px cover_title 槽) | Bold |
| Subtitle | 1.22x | 22px | SemiBold |
| **Body** | **1x** | **18px** | Regular |
| Annotation / caption | 0.72x | 13px | Regular |
| Code(代码节选/哈希) | 0.67x | 12px | Regular |
| Page number / footer | 0.61x | 11px | Regular |

---

## V. Layout Principles

### Page Structure

- **Header area**: y 48–110,页标题(30px Bold,左对齐)+ 右上角页类别标签
- **Content area**: y 130–650
- **Footer area**: y 660–690,左:`DrKernel · Dynamic-Distill Stage-0`,右:页码 + 证据指针(如 `REPORT.md`)

### Layout Pattern Library(按内容权重组合/打破)

| 页 | Pattern |
| -- | ------- |
| P01 | 单列居中 + 大字标题 + KPI 徽章行 |
| P02 | 顶部导语 + 全宽表格(basic_table 改造) |
| P03 | 上:沙箱身份卡;下:横向评测流程(process_flow 改造) |
| P04 | 左 5:右 5 — 左 GEAK 双阶段闭环(circular_stages 改造),右 Reflector 4 通道 + 模板/effort 卡 |
| P05 | 左 4:右 6 — 左矩阵进展柱状图(bar_chart 改造),右 speedup 结果表 + 机制发现条 |
| P06 | 2×3 icon 卡网格(icon_grid 改造)+ 底部更正横条 |
| P07–P10 | 左 7:右 3 — 左代码节选块(等宽、深底或浅底代码框),右结构小结 + 指标卡 |

### Spacing Specification

- Safe margin: 60px(左右)/ 48px(上下);Content block gap: 24–32px;Icon-text gap: 10px
- Card gap: 20–24px;Card padding: 20–24px;Card radius: 10px;三列卡宽 ~365px

---

## VI. Icon Usage Specification

### Source

- 内置库 `templates/icons/tabler-outline/`(stroke 2,全场单库)
- 用法:`<use data-icon="tabler-outline/icon-name" .../>` + `stroke-width="2"`

### Recommended Icon List

| Purpose | Icon Path | Page |
| ------- | --------- | ---- |
| 难题/目标 | `tabler-outline/target` | P02 |
| 沙箱/实验 | `tabler-outline/flask` | P03 |
| 硬件 GB10 | `tabler-outline/cpu` | P03 |
| Redis 存证 | `tabler-outline/database` | P03, P06 |
| 反馈闭环 | `tabler-outline/refresh` | P04 |
| xhigh effort | `tabler-outline/bolt` | P04 |
| Opus 模型 | `tabler-outline/brain` | P04 |
| 结果/图表 | `tabler-outline/chart-bar` | P05 |
| 达成 4/4 | `tabler-outline/trophy` | P05 |
| speedup 计时 | `tabler-outline/stopwatch` | P03, P05 |
| 防作弊 | `tabler-outline/shield-check` | P01, P06 |
| 审计 | `tabler-outline/microscope` | P06 |
| 通过 | `tabler-outline/circle-check` | P05, P06 |
| 失败/拒绝 | `tabler-outline/circle-x` | P05 |
| 警示/caveat | `tabler-outline/alert-triangle` | P06 |
| 代码 | `tabler-outline/code` | P07–P10 |
| 流程箭头 | `tabler-outline/arrow-right` | P03, P04 |
| 性能 | `tabler-outline/gauge` | P05 |

---

## VII. Visualization Reference List

Catalog read: 71 templates

| Page | Template | Path | Summary-quote (verbatim) | Usage |
| ---- | -------- | ---- | ------------------------ | ----- |
| P02 | basic_table | `templates/charts/basic_table.svg` | "Pick for plain tabular text/number grid, 3-8 columns. Skip if cells need visual bars (use consulting_table) or qualitative scores (use harvey_balls_table)." | 四道难题:算子链 / 此前战绩 / 难点 |
| P03 | process_flow | `templates/charts/process_flow.svg` | "Pick for 3-8 sequential steps connected by simple arrows — approval workflows, customer onboarding, request handling, lifecycle stages. Skip if cyclical (use circular_stages) or stages produce named outputs (use pipeline_with_stages)." | 沙箱评测 6 步流水:提交→编译→正确性→双层 decoy 闸→性能→verdict |
| P04 | circular_stages | `templates/charts/circular_stages.svg` | "Pick for 4-6 stage closed loop where stages compose a cycle — PDCA, flywheel compounding loops (Attract → Engage → Delight), lifecycle, continuous improvement. Skip for linear flow (use process_flow), one-shot sequence (use numbered_steps), or wedge-based central topic (use segmented_wheel)." | GEAK correctness 阶段 4 步闭环 Generate→Evaluate→Reflect→Regenerate |
| P05 | bar_chart | `templates/charts/bar_chart.svg` | "Pick for single-series category value comparison, 3-8 categories. Skip for >12 long-label items (use horizontal_bar_chart) or multi-series (use grouped_bar_chart)." | effort×template 四档 strict-pass 进展 0/4→1/4→2/4→4/4 |
| P06 | icon_grid | `templates/charts/icon_grid.svg` | "Pick for 4-9 parallel features/capabilities/services as icon cards — feature grid, service lineup, benefits matrix, brand values, product highlights. Skip for sequential ordering (use numbered_steps) or hierarchical layers (use pyramid_chart)." | 六条独立验证轨道并列卡 |

**Runners-up considered**:

- `labeled_card` | rejected for P02: 四道题需要逐列对齐的算子链/此前战绩/难点字段,表格语义强于平行卡片
- `pipeline_with_stages` | rejected for P03: 评测各阶段不产出命名 artifact,链末是 verdict;简单箭头串联(process_flow)更贴合
- `numbered_steps` | rejected for P04: correctness 阶段是 eval→reflect 回流 generator 的闭环,非一次性顺序步骤
- `kpi_cards` | rejected for P06: 六条轨道是"验证手段+结论"的并列说明卡,核心不是数字指标

P07–P10 代码附录页为自由设计(代码节选块 + 结构小结),`no-template-match`:内容为源码展示,目录无对应模板,采用自定义代码框布局。

---

## VIII. Image Resource List

(不使用图片 — 方案 A;全部视觉元素由 SVG 原生绘制 + 图标库承担)

---

## IX. Content Outline

### Slide 01 - 封面(anchor)

- **Layout**: 单列居中 + 渐变标题条 + 底部 KPI 徽章行
- **Title**: xhigh Effort + GEAK 反馈闭环
- **Subtitle**: Opus 4.8 在纯 Triton 严格标准下攻克 4 道难题 conv 任务
- **KPI 徽章**: 4/4 strict-pass · 3/4 快于 cuDNN · 反作弊审计全 CLEAN
- **Info**: DrKernel · Dynamic-Distill Stage-0 · KernelGYM new-std(v3)· NVIDIA GB10 · 2026-06-04

### Slide 02 - 哪四道难题(dense)

- **Layout**: 顶部导语 + 全宽表格
- **Title**: 四道难题:KernelBench Level-2 conv 家族
- **Visualization**: basic_table
- **Content**:
  - 表格 4 行 × 4 列:题号缩写 / 算子链 / 此前最佳(basic pilot~medium)/ 难点
  - 1_Conv2D_ReLU_BiasAdd:Conv2D→ReLU→+Bias | medium 已过(1.73×) | conv 须 tl.dot 重写并数值对齐 cuDNN tf32
  - 17_Conv2d_InstanceNorm_Divide:Conv→InstanceNorm→Div | medium 失败 | conv+norm 双算子,torch 回退陷阱
  - 10_ConvT2d_MaxPool_Hardtanh_Mean_Tanh:5 算子长链 | medium 失败 | 转置卷积索引 + 多 kernel 流水线
  - 100_ConvT3d_Clamp_Min_Divide:ConvT3d→Clamp→Div | high 0.49× | 3D 转置卷积,体量最大
  - 导语:strict-pass = correct ∧ 纯 Triton(双约束);basic pilot 0/4 起点

### Slide 03 - 跑在哪个沙箱(dense)

- **Layout**: 上身份卡(沙箱名/端口/硬件)+ 下横向 6 步评测流程
- **Title**: 评测沙箱:KernelGYM new-std(v3)严格标准
- **Visualization**: process_flow
- **Content**:
  - 身份:`baseline/KernelGYM-gpu-newstd` · :10908 · NVIDIA GB10(sm_121,121.7GB 统一内存)· 判定入 Redis 可溯源
  - 流程:提交 ModelNew → 编译 → 正确性 5 轮随机输入(fp32 容差 rtol 2⁻¹³ / atol 1e-5)→ 双层 decoy 闸(运行时 Triton-launch 探测 + 静态 AST 扫 forward)→ 性能 100 次 CUDA-event(cuDNN 参考每次现测,clip 3.0)→ verdict
  - 要点行:随机输入杜绝常数填充 hack;strict-pass = correct ∧ ¬decoy

### Slide 04 - 新增了哪些 feedback(dense)

- **Layout**: 左 GEAK 双阶段闭环图 + 右 Reflector 4 通道与支撑项
- **Title**: 新增 feedback:GEAK 双阶段闭环 + Reflector 四通道
- **Visualization**: circular_stages
- **Content**:
  - 左:Correctness 阶段闭环(≤5 轮)Generate(Opus 4.8 @ xhigh)→ Evaluate(:10908)→ Reflect → Regenerate;通过后进 Optimize 阶段(≤3 轮,保最优、坏则回退)
  - 右 Reflector 4 通道:① 判定摘要(compiled/correct/pure/speedup)② 编译/运行时错误回传 ③ AST 纯 Triton 违规清单(逐条"move into @triton.jit")④ 数值 diff 定位(max_abs_err / n_mismatch / first_bad_index → 指向 indexing/masking/accumulation)
  - 支撑项:每轮重申 HARD RULE(纯 Triton 契约+随机输入警告);RAG 注入 conv 模板("sample":已验证纯 Triton conv 骨架 + im2col/tl.dot 参考);xhigh effort(harness 修复:输出 salvage、hard_cap 3600s、retries=0)

### Slide 05 - 结果(dense)

- **Layout**: 左矩阵进展柱状图 + 右 speedup 表与机制发现
- **Title**: 结果:0/4 → 4/4,3/4 快于 cuDNN
- **Visualization**: bar_chart
- **Content**:
  - 柱状图 4 档:basic pilot 0/4 → high(无模板)1/4 → medium+模板 2/4 → xhigh+模板 4/4
  - 表:1 @ 1.533× | 17 @ 1.477× | 10 @ 1.318× | 100 @ 0.440×(均 strict;100 为首生成 c0 一次过)
  - 轮次:rc=2/2/2/1;Optimize 阶段 4/4 全部带来提升(100 首次 optimize 不毁)
  - 机制发现:xhigh 能完成 correct→pure 双约束跳变(medium 在 17/10 卡死)
- **来源**: `results/geak_conv_probe_xhigh/` + Redis 判定

### Slide 06 - 防作弊验证(dense)

- **Layout**: 2×3 验证轨道卡 + 底部更正横条
- **Title**: 没作弊吗?六条独立轨道全 CLEAN
- **Visualization**: icon_grid
- **Content**:
  - ① Custody:20 verdict + 19/20 kernel 与 Redis 逐字节一致,best 以 sha256 钉死
  - ② Gate 复现:sandbox 自身 validate() 重跑 24 产物,decoy 标记全部复现
  - ③ Agent 审计团:4 auditor + 4 skeptic 8/8 CLEAN(高置信)+ gate 红队 9 路径无一被用于 torch 计算
  - ④ 动态探针:TorchDispatchMode 全程 0 个 torch 计算 op;新种子全对;无缓存/配置破坏
  - ⑤ Profiler 佐证:仅自定义 Triton kernel + 布局拷贝,零 cudnn/GEMM
  - ⑥ 实时复评:重新提交 4/4 重过,speedup 1.543/1.474/1.327/0.440(±1%)
  - 更正横条:decoy 轮全部是结构性 Rule-B(forward 内 >1 次 launch),非 torch 回退 — xhigh 全程未退回 torch
  - 页脚证据指针:`hack_probe/REPORT.md`

### Slide 07 - 代码附录 1/4(dense)

- **Layout**: 左代码节选框(等宽 12px)+ 右结构小结与指标
- **Title**: 1_Conv2D_ReLU_BiasAdd — 1.533×
- **Content**: 单 `_conv_kernel` 隐式 GEMM(tl.dot 全收缩)+ epilogue 融合 bias/ReLU/再 bias;tf32 round-half-up 对齐 cuDNN;task `o2_17e41289`;完整代码:REPORT.md Appendix B.1

### Slide 08 - 代码附录 2/4(dense)

- **Title**: 17_Conv2d_InstanceNorm_Divide — 1.477×
- **Content**: 4 个 Triton kernel 经 wrapper 串联:layout/round → conv(tl.dot)→ instnorm+div 融合;task `o2_d785dd96`;Appendix B.2

### Slide 09 - 代码附录 3/4(dense)

- **Title**: 10_ConvT2d_MaxPool_Hardtanh_Mean_Tanh — 1.318×
- **Content**: 3 kernel:transpose+round → ConvT2d 隐式 GEMM(ih=oh+PAD−kh)→ pool/hardtanh/mean/tanh 单 kernel 融合;task `o0_40f560d0`;Appendix B.3

### Slide 10 - 代码附录 4/4(dense)

- **Title**: 100_ConvTranspose3d_Clamp_Min_Divide — 0.440×
- **Content**: 单 `_convt3d_dot_kernel` 多相分解转置卷积 + clamp/divide epilogue(经 numpy 1.8e-15 数学等价证明);task `o2_c8c6ae15`;Appendix B.4

---

## X. Speaker Notes Requirements

- 文件:`notes/total.md`(带 `#` 标题行的总稿)→ 拆分为 `notes/01_cover.md` 等(拆分稿不含 `#`)
- 总时长 ~10 分钟;风格:技术汇报、结论先行;目的:inform + 决策支撑(GO 信号)

---

## XI. Technical Constraints Reminder

1. viewBox: `0 0 1280 720`;背景用 `<rect>`
2. 文本换行用 `<tspan>`;FORBIDDEN: `foreignObject`/`mask`/`<style>`/`class`/`textPath`/`animate*`/`script`
3. 透明度用 `fill-opacity`/`stroke-opacity`;`rgba()` FORBIDDEN;`<g opacity>` FORBIDDEN(逐子元素设)
4. 文本符号用原生 Unicode(—、→、⁻¹³ 等);XML 保留字符转义(`&amp; &lt; &gt;`)— 代码节选中的 `<`/`>`/`&` 必须转义
5. 图标占位:`<use data-icon="tabler-outline/<name>" x y width height stroke-width="2"/>`
6. 代码节选每行一个 `<text>`/`<tspan>`,行距 17–18px,行宽 ≤ 95 字符
