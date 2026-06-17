# npu_conv10_review - Design Spec

> Honest internal technical review of the netretry NPU conv-10 run. Anthropic brand identity, English, full technical depth (per-problem table + HF32 code + pass/fail analysis).

## I. Project Information

| Item | Value |
| ---- | ----- |
| **Project Name** | npu_conv10_review |
| **Canvas Format** | PPT 16:9 (1280×720) |
| **Page Count** | 12 |
| **Design Style** | B) General Consulting + Anthropic restrained-tech / research-update |
| **Target Audience** | Internal DrKernel / dynamic-distillation engineers + technical reviewers |
| **Use Case** | Internal technical review readout of run `npu_conv10_xhigh_correct_r3_netretry_20260615` |
| **Created Date** | 2026-06-16 |

---

## II. Canvas Specification

| Property | Value |
| -------- | ----- |
| **Format** | PPT 16:9 |
| **Dimensions** | 1280×720 |
| **viewBox** | `0 0 1280 720` |
| **Margins** | left/right 64px, top/bottom 48px |
| **Content Area** | 1152×624 (safe area) |

---

## III. Visual Theme

### Theme Style

- **Style**: Anthropic restrained-tech / research-update (Mode B — let the data speak, conclusion-first)
- **Theme**: Light theme
- **Tone**: Tech-forward, professional, honest, restrained; no hype

### Color Scheme

| Role | HEX | Purpose |
| ---- | --- | ------- |
| **Background** | `#FFFFFF` | Page background |
| **Secondary bg** | `#F8FAFC` | Card / panel background, code block surface |
| **Primary** | `#D97757` | Anthropic orange — title accents, rules, key marks, icons |
| **Accent** | `#4A90D9` | Tech blue — process / flow (cross-site loop), links |
| **Secondary accent** | `#191919` | Near-black — dark takeaway bands, chart base |
| **Body text** | `#191919` | Main body text |
| **Secondary text** | `#64748B` | Captions, annotations, table secondary cells |
| **Tertiary text** | `#94A3B8` | Footers, page numbers |
| **Border/divider** | `#E2E8F0` | Card borders, table rules, dividers |
| **Success** | `#10B981` | PASS rows / chips (mint green) |
| **Warning** | `#EF4444` | FAIL rows / chips, caveats (coral red) |

> The first three rows are the official Anthropic triad (`#D97757` / `#191919` / `#FFFFFF`). Green/red map to PASS/FAIL in the results table; blue marks the cross-site flow. No AI images — `AI Image Strategy` section intentionally omitted.

### Gradient Scheme

```xml
<!-- Cover / title accent gradient (Anthropic orange) -->
<linearGradient id="titleGradient" x1="0%" y1="0%" x2="100%" y2="0%">
  <stop offset="0%" stop-color="#D97757"/>
  <stop offset="100%" stop-color="#E89B7D"/>
</linearGradient>

<!-- Cover decorative wash -->
<radialGradient id="bgDecor" cx="82%" cy="18%" r="55%">
  <stop offset="0%" stop-color="#D97757" stop-opacity="0.12"/>
  <stop offset="100%" stop-color="#D97757" stop-opacity="0"/>
</radialGradient>
```

---

## IV. Typography System

### Font Plan

**Typography direction**: Anthropic restrained sans (official Styrene A / Anthropic Sans **require install or PPTX embed**; this deck is not embedding, so it uses the brand's own Arial fallback chain — clean and PPT-safe). Title vs body separated by **weight**, not family.

| Role | Chinese | English | Fallback tail |
| ---- | ------- | ------- | ------------- |
| **Title** | `"Microsoft YaHei"` | `Arial`, `"Helvetica Neue"` | `sans-serif` |
| **Body** | `"Microsoft YaHei"` | `Arial`, `"Helvetica Neue"` | `sans-serif` |
| **Emphasis** | `"Microsoft YaHei"` | `Arial` | `sans-serif` |
| **Code** | — | `Consolas`, `"Courier New"` | `monospace` |

**Per-role font stacks**:

- Title: `Arial, "Helvetica Neue", "Microsoft YaHei", sans-serif` (weight 700)
- Body: `Arial, "Helvetica Neue", "Microsoft YaHei", sans-serif` (weight 400)
- Emphasis: same as Body (weight 700)
- Code: `Consolas, "Courier New", monospace`

### Font Size Hierarchy

**Baseline**: Body font size = **18px** (table- and code-dense technical review).

| Purpose | Ratio | px @ body=18 | Weight |
| ------- | ----- | ------------ | ------ |
| Cover title | ~3.1x | 56 | Bold |
| Hero number (3/10, 0.01–0.03×) | ~3.5x | 64 | Heavy |
| Page title | ~1.7x | 30 | Bold |
| Subtitle / section label | ~1.2x | 22 | SemiBold |
| **Body** | **1x** | **18** | Regular |
| Code | ~0.85x | 15 | Regular (mono) |
| Annotation / caption | ~0.75x | 13–14 | Regular |
| Page number / footnote | ~0.6x | 11 | Regular |

---

## V. Layout Principles

### Page Structure

- **Header area**: ~96px — page title + Anthropic orange rule; small mark in top-right corner (optional, not every page)
- **Content area**: ~528px — tables / cards / code / diagrams
- **Footer area**: ~40px — deck tag "Internal technical review · 2026-06-16" left, page number right

### Layout Pattern Library (combine or break as content demands)

| Pattern | Used for |
| ------- | -------- |
| Single column centered | Cover, TL;DR hero, Why-slow hero |
| Asymmetric split (3:7) | Setup (label/value), What-passed (list + detail) |
| Full-width table | Results-at-a-glance (10-row per-problem table) |
| Three/four column cards | Takeaways, failure clusters, next steps |
| Code panel + side note | HF32 insight (code block left, annotation right) |
| Dark takeaway band | Bottom-of-page one-line conclusions |

### Spacing Specification

| Element | Project value |
| ------- | ------------- |
| Safe margin | 64px L/R, 48px T/B |
| Content block gap | 28px |
| Icon-text gap | 12px |
| Card gap | 24px |
| Card padding | 24px |
| Card border radius | 12px |
| Table row height | ~40px |
| Line-height | 1.5× body |

---

## VI. Icon Usage Specification

### Source

- **Built-in library**: `tabler-outline` (stroke), deck-wide `stroke_width: 2`. Anthropic logo assets (`anthropic_mark.svg`, `anthropic_claude_lockup.svg`) used on cover/closing only.
- **Usage**: `<use data-icon="tabler-outline/<name>" .../>`

### Recommended Icon List

| Purpose | Icon Path | Page |
| ------- | --------- | ---- |
| PASS chip | `tabler-outline/circle-check` | P02, P05, P06 |
| FAIL chip | `tabler-outline/circle-x` | P05, P08 |
| Key finding / insight | `tabler-outline/bulb` | P02, P07 |
| NPU hardware | `tabler-outline/cpu` | P03, P04 |
| Cross-site loop | `tabler-outline/exchange` | P03 |
| Experiment config | `tabler-outline/settings` | P04 |
| Results overview | `tabler-outline/chart-bar` | P05 |
| Code / HF32 | `tabler-outline/code` | P07 |
| Bit manipulation | `tabler-outline/binary` | P07 |
| Caveat / risk | `tabler-outline/alert-triangle` | P02, P09, P10 |
| Speed / runtime | `tabler-outline/gauge` | P09 |
| Takeaways checklist | `tabler-outline/list-check` | P10 |
| Goal / target | `tabler-outline/target` | P04, P11 |
| Next steps | `tabler-outline/rocket` | P11 |
| Evidence / files | `tabler-outline/file-text` | P12 |

---

## VII. Visualization Reference List

Catalog read: visualizations in this deck are **custom hand-authored** (per-problem results table with PASS/FAIL status chips on P05; a small horizontal speedup bar comparing the 3 passers on P06; failure-cluster cards on P08). None map cleanly to a `templates/charts/` catalog template, so this deck uses `no-template-match` custom layouts and `page_charts` is omitted. Fewer than 3 catalog-chart viz pages — this is a tables-and-code technical review, not a data-dashboard deck.

---

## VIII. Image Resource List

No content images (Image approach **A — No images**). All visuals are SVG-native tables, cards, a code panel, and a small flow diagram. Brand logo SVGs (`templates/anthropic_mark.svg`, `templates/anthropic_claude_lockup.svg`) are vector brand assets, not content images. Step 5 (Image Acquisition) is skipped.

---

## IX. Content Outline

### Part 1: Frame

#### Slide 01 - Cover
- **Layout**: Single column centered + Anthropic lockup top-left, decorative orange wash top-right
- **Title**: Opus as Teacher: Pure-Triton Conv Kernels for Ascend NPU
- **Subtitle**: 10-problem correctness run · cross-site verified · 2026-06-15
- **Info**: Internal technical review — DrKernel dynamic distillation (Stage-0) · run `npu_conv10_xhigh_correct_r3_netretry`

#### Slide 02 - TL;DR
- **Layout**: Hero number left (3/10) + 3 stacked takeaway lines right; dark band footer with the one-line framing
- **Title**: TL;DR — a feasibility probe, not a perf result
- **Content**:
  - **3 / 10 correct (30%)** — all 3 passers pure-Triton + AST-clean
  - Speedups **0.01–0.03×** *by design* (correctness-only, optimization off)
  - **Key finding:** Opus self-discovered **HF32** numeric emulation to match the NPU Cube unit

### Part 2: Setup

#### Slide 03 - Context / why
- **Layout**: Left rationale column + right cross-site flow diagram (GB10 → Ascend910 → verdict)
- **Title**: Why this experiment
- **Content**:
  - DrKernel dynamic distillation — Opus is the *teacher* under a GEAK feedback loop
  - Input = 139 KernelBench-style conv refs the China NPU side couldn't pass; this run = first 10
  - Cross-site loop: GB10 emits Triton → China Ascend 910 verifier → verdict returns via VPS relay
  - Question: *can Opus produce correct pure-Triton conv on a different ISA (Ascend NPU, not CUDA)?*

#### Slide 04 - Experimental setup
- **Layout**: Asymmetric split — config table left, gate/metric note right
- **Title**: Experimental setup
- **Content**:
  - Teacher Opus @ **xhigh**; GEAK loop; `GOAL=correct`, `max_rounds=3`, `m_optimize=0`
  - Hardware Ascend 910 (`Ascend910_9362`, npu:1)
  - Pass gate = correctness **AND** pure-Triton (AST decoy gate)
  - speedup = reference_runtime / kernel_runtime; problem set `problems_npu_conv.jsonl` ×10

### Part 3: Results

#### Slide 05 - Results at a glance
- **Layout**: Full-width 10-row table with PASS/FAIL status chips
- **Title**: Results at a glance — 3 / 10 correct
- **Visualization**: custom per-problem table (id · op · sizes · status · rounds · speedup)
- **Content**: all 10 problems; 1082/1093/1360 green, the other 7 red (exhausted 3 rounds)

#### Slide 06 - What passed
- **Layout**: Three cards (one per passer) + small speedup bar
- **Title**: What passed
- **Content**:
  - 1082 Conv2D+div+relu — one-shot (r0), 0.0322×
  - 1360 Conv1D — one-shot (r0), 0.0140×
  - 1093 Conv2D+tanh+avgpool — r1, 0.0101× (two-kernel decomposition)
  - Common shape: single/double fused conv, simple epilogue, small–medium sizes

#### Slide 07 - Key insight: HF32 numeric emulation
- **Layout**: Code panel (left ~7) + annotation column (right ~3)
- **Title**: Key insight — HF32 numeric emulation (self-discovered)
- **Content**:
  - Ascend Cube does matmul in reduced precision (HF32, 11-bit mantissa); naïve fp32 fails the numeric tolerance vs the NPU reference
  - Opus's fix: round every fp32 operand to HF32 before the FMA — two variants (`_hf32` bitcast & Veltkamp split `C=4097`)
  - Code snippet (both variants); 11b×11b fits fp32 exactly
  - **Not prompted** — derived across rounds; the headline result

#### Slide 08 - What failed & why
- **Layout**: Three failure-cluster cards + a near-miss callout
- **Title**: What failed — and why
- **Content**:
  - Structural / dynamic Python: 1420 module_dict, 1532 embedding+F.conv1d
  - Higher-dim / heavier: 1640 Conv3D (asymmetric (3,5,7)), 1203 dual-conv b64, 154 512-OC
  - Near-miss: 173 Conv1D+relu failed though simpler 1360 Conv1D & 1082 Conv2D+relu passed
  - Wall at max_rounds=3: structural ops + higher-dim conv

### Part 4: Read & forward

#### Slide 09 - Why the kernels are slow (and why that's fine here)
- **Layout**: Hero number (0.01–0.03×) + reasons + contrast callout; breathing
- **Title**: Why the kernels are slow — by design
- **Content**:
  - ~30–100× slower than the NPU reference
  - Cause: correctness-only, no tiling/vectorization + HF32 overhead
  - This run answers "can it be correct," not "is it fast"
  - Contrast: 2026-06-04 GPU/CUDA conv probe *with* optimization → 1.3–1.5× over cuDNN

#### Slide 10 - Takeaways
- **Layout**: Two columns — ✅ wins (green) / ⚠️ limits (red)
- **Title**: Takeaways
- **Content**:
  - ✅ Feasibility shown for simple fused conv on Ascend pure-Triton
  - ✅ Cross-hardware numeric reasoning (HF32) emerges unprompted
  - ⚠️ 30% ceiling at r3, correctness-only
  - ⚠️ Structural & higher-dim ops are the wall; ⚠️ no perf story yet (by design)

#### Slide 11 - Next steps
- **Layout**: Four numbered step cards
- **Title**: Next steps
- **Content**:
  - Run scripted `GOAL=fast, max_rounds=5` for a perf story on the 3 passers
  - Raise rounds / targeted hint for the 173 near-miss
  - Add explicit handling for structural ops (module_dict, embedding) + Conv3D
  - Scale beyond 10 toward the full 139-problem set

#### Slide 12 - Appendix / evidence
- **Layout**: Single column reference list + closing Anthropic mark
- **Title**: Appendix — evidence & reproduce
- **Content**:
  - results.jsonl + per-round transcripts paths
  - problem set / list paths
  - reproduce command; Redis recovery note

---

## X. Speaker Notes Requirements

One speaker note file per page in `notes/`, filename matching the SVG (e.g. `01_cover.md`). Style: formal-conversational, conclusion-first. Purpose: report/inform. Total target ~10–12 min. Notes carry the spoken framing + the exact numbers a presenter should cite.

---

## XI. Technical Constraints Reminder

### SVG Generation Must Follow:
1. viewBox `0 0 1280 720`; background via `<rect>`.
2. Text wrapping via `<tspan>`; `<foreignObject>` FORBIDDEN.
3. Transparency via `fill-opacity` / `stroke-opacity`; `rgba()` FORBIDDEN.
4. FORBIDDEN: `mask`, `<style>`, `class`, `foreignObject`, `textPath`, `animate*`, `script`, `@font-face`, `<symbol>`+`<use>` (icons use `<use data-icon>` placeholders, resolved at finalize).
5. Raw Unicode for typographic symbols (`—`, `→`, `×`, `≈`); HTML named entities FORBIDDEN. Escape XML reserved chars: `R&amp;D`, `error &lt; 5%`.
6. `<g opacity>` FORBIDDEN — set opacity per child element.
7. Code block on P07: monospace `<tspan>` lines on a `#F8FAFC` panel; escape `&` `<` `>` (e.g. `acc &lt;&lt;` not present, but `&amp;` for bitmask `&`).
