"""Build kernel_agent_tracker.xlsx — 6 tabs, Dashboard first. Import-clean for Google Sheets/Feishu."""
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
from openpyxl.utils import get_column_letter

OUT = "/home/yubaifeng/e84381970/drkernel-lab/docs/kernel_agent_tracker.xlsx"
DV_ROW = 200

HFILL = PatternFill("solid", fgColor="1F3864")
ACCENT = PatternFill("solid", fgColor="2E5496")
HFONT = Font(name="Arial", bold=True, color="FFFFFF", size=11)
BFONT = Font(name="Arial", size=10)
TITLE = Font(name="Arial", bold=True, size=16, color="1F3864")
H2 = Font(name="Arial", bold=True, size=11, color="FFFFFF")
H2DARK = Font(name="Arial", bold=True, size=11, color="1F3864")
thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
WRAP = Alignment(wrap_text=True, vertical="top")
GREEN = PatternFill("solid", fgColor="C6EFCE")
YELLOW = PatternFill("solid", fgColor="FFEB9C")
RED = PatternFill("solid", fgColor="FFC7CE")
GRAY = PatternFill("solid", fgColor="D9D9D9")
AMBER = PatternFill("solid", fgColor="FFD966")

DV = {
    "status": '"Not started,In progress,Blocked,Done,Parked,Active"',
    "hml": '"H,M,L"', "yn": '"Yes,No,Partial"', "tried": '"Yes,No,Planned"',
    "type": '"Success,Failure"', "train": '"Training,Training-free"',
    "verified": '"Yes,No,Pending,Partial"',
}
WIDE = {"Approach / Config", "Scaffold / Method", "Method / Combo", "Data Source (+iterated?)",
        "Hypothesis / Action", "Root Cause", "Notes", "Next Step", "Mitigation",
        "Theoretical Headroom", "Opt Techniques", "Best Closed-Model Impl (link)",
        "Source / Evidence", "Description", "Eval Result", "Loss / Reward"}


def add_table(ws, headers, rows, *, freeze="A2", numfmt=None, dvmap=None,
              status_cols=None, type_cols=None, hml_cols=None, scale_cols=None):
    numfmt = numfmt or {}
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.fill, cell.font, cell.alignment, cell.border = HFILL, HFONT, WRAP, BORDER
        ws.column_dimensions[get_column_letter(c)].width = 40 if h in WIDE else min(max(len(h) + 3, 13), 26)
    for r, row in enumerate(rows, 2):
        for c, val in enumerate(row, 1):
            cell = ws.cell(row=r, column=c, value=val)
            cell.font, cell.alignment, cell.border = BFONT, WRAP, BORDER
            if c in numfmt:
                cell.number_format = numfmt[c]
    ws.freeze_panes = freeze
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(2, len(rows) + 1)}"
    for col, key in (dvmap or {}).items():
        dv = DataValidation(type="list", formula1=DV[key], allow_blank=True, showErrorMessage=False)
        ws.add_data_validation(dv); L = get_column_letter(col); dv.add(f"{L}2:{L}{DV_ROW}")
    def cf(cols, pairs):
        for col in cols or []:
            L = get_column_letter(col); rng = f"{L}2:{L}{DV_ROW}"
            for txt, fill in pairs:
                ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=[f'"{txt}"'], fill=fill))
    cf(status_cols, [("Done", GREEN), ("Active", GREEN), ("In progress", YELLOW),
                     ("Blocked", RED), ("Open", RED), ("Parked", GRAY), ("Not started", GRAY)])
    cf(type_cols, [("Success", GREEN), ("Failure", RED)])
    cf(hml_cols, [("H", RED), ("M", AMBER), ("L", GREEN)])
    for col in (scale_cols or []):
        L = get_column_letter(col)
        ws.conditional_formatting.add(f"{L}2:{L}{DV_ROW}", ColorScaleRule(
            start_type="num", start_value=0, start_color="F8696B",
            mid_type="percentile", mid_value=50, mid_color="FFEB84",
            end_type="num", end_value=1, end_color="63BE7B"))


wb = Workbook()

# ============ 1. DASHBOARD (first page) ============
ws = wb.active; ws.title = "Dashboard"
for col, w in zip("ABCDE", (40, 18, 16, 16, 46)):
    ws.column_dimensions[col].width = w

def d(r, c, v, font=BFONT, fill=None, fmt=None, border=False):
    cell = ws.cell(row=r, column=c, value=v); cell.font = font; cell.alignment = WRAP
    if fill: cell.fill = fill
    if fmt: cell.number_format = fmt
    if border: cell.border = BORDER
    return cell

def section(r, label):
    c = ws.cell(row=r, column=1, value=label); c.font = H2; c.fill = ACCENT; c.alignment = WRAP
    for cc in range(2, 6):
        ws.cell(row=r, column=cc).fill = ACCENT

def thead(r, labels):
    for i, t in enumerate(labels, 1):
        c = ws.cell(row=r, column=i, value=t); c.font = HFONT; c.fill = HFILL; c.alignment = WRAP; c.border = BORDER

d(1, 1, "Kernel-Agent Tracker — Dashboard", TITLE)
d(2, 1, "At a glance: how we stand vs SOTA, top fruit to pick, open gaps. Update curated blocks weekly; numbers trace to repo Source columns.")
d(3, 1, "Last updated"); d(3, 2, "2026-06-16")

r = 5
section(r, "CURRENT STANDINGS  (curated — best of each line)"); r += 1
thead(r, ["Approach", "Correctness", "fast@1.5", "Best Speedup", "Note"]); r += 1
for row in [
    ["Our training-free (Opus + GEAK)", 1.00, 0.75, 5.47, "Beats trained 8B on hard ops: conv 4/4 strict-pass, GEMM up to 5.47x"],
    ["DR.Kernel 8B (best trained / SOTA)", 0.60, 0.10, 1.16, "Correct-ish but speed plateau — fast@1.5 stuck ~10% even after 3 turns"],
    ["No-scaffold baseline", 0.16, "—", "—", "16/100 strict-pass — shows how much the GEAK scaffold lifts"],
]:
    for i, v in enumerate(row, 1):
        cell = d(r, i, v, border=True)
        if i == 2 or i == 3: cell.number_format = "0.0%"
        if i == 4 and isinstance(v, float): cell.number_format = '0.00"x"'
    r += 1

r += 1
section(r, "KPIs  (auto)"); r += 1
thead(r, ["Metric", "Value"]); r += 1
for label, f, fmt in [
    ("Approaches logged (Results & SOTA)", "=COUNTA('Results & SOTA'!A2:A200)", "0"),
    ("Avg correctness (logged runs)", "=IFERROR(AVERAGE('Results & SOTA'!H2:H200),\"\")", "0.0%"),
    ("Best geomean speedup logged", "=IFERROR(MAX('Results & SOTA'!L2:L200),\"\")", '0.00"x"'),
    ("Open bottlenecks", "=COUNTIF('Bottlenecks & LHF'!I2:I200,\"Not started\")", "0"),
    ("Open failure modes", "=COUNTIF('Success & Failure Modes'!I2:I200,\"Open\")", "0"),
]:
    d(r, 1, label, border=True); d(r, 2, f, fmt=fmt, border=True); r += 1

r += 1
section(r, "TOP PRIORITIES  (low-hanging fruit — see Bottlenecks tab)"); r += 1
thead(r, ["#", "Action", "Owner", "Status"]); r += 1
dv = DataValidation(type="list", formula1=DV["status"], allow_blank=True, showErrorMessage=False)
ws.add_data_validation(dv); dv.add(f"D{r}:D{r+2}")
ws.conditional_formatting.add(f"D{r}:D{r+5}", CellIsRule(operator="equal", formula=['"Done"'], fill=GREEN))
ws.conditional_formatting.add(f"D{r}:D{r+5}", CellIsRule(operator="equal", formula=['"Not started"'], fill=GRAY))
for row in [
    [1, "Distill Opus speed-traces -> fix 8B fast@1.5 plateau", "team", "Not started"],
    [2, "Run RL-without-SFT & prompt-tuning ablations (cheap; answer open Qs)", "team", "Not started"],
    [3, "Triage 139 failing NPU convs by topology", "China verifier", "Not started"],
]:
    for i, v in enumerate(row, 1): d(r, i, v, border=True)
    r += 1

r += 1
section(r, "KEY OPEN GAPS"); r += 1
for g in [
    "• Prompt-tuning vs training comparison — NOT run yet (user asked)",
    "• RL without SFT cold-start — NOT tested",
    "• 139 NPU convs still failing — GPU wins don't yet transfer to the real target",
    "• 8B fast@1.5x stuck ~10% even after 3 feedback turns — the core bottleneck",
]:
    d(r, 1, g); r += 1

r += 1
section(r, "CONTACTS  (接口人)"); r += 1
thead(r, ["Team / Effort", "Contact", "Access", "Channel"]); r += 1
dv = DataValidation(type="list", formula1=DV["yn"], allow_blank=True, showErrorMessage=False)
ws.add_data_validation(dv); dv.add(f"C{r}:C{r+3}")
for row in [
    ["Our team (training-free + NPU)", "yubaifeng / yiju-zhao", "Yes", "GitHub / internal"],
    ["HKUST-NLP DR.Kernel", "(fill: HKUST-NLP lead)", "Partial", "HF / GitHub / paper"],
    ["China-side NPU verifier", "(fill: verifier lead)", "Partial", "internal queue-relay"],
    ["ByteDance CUDA Agent", "(none)", "No", "arXiv:2602.24286 only"],
]:
    for i, v in enumerate(row, 1): d(r, i, v, border=True)
    r += 1

r += 1
section(r, "TABS GUIDE"); r += 1
for t in [
    "Results & SOTA — scoreboard: us vs trained models vs baselines",
    "Methods & Experiments — what we tried (SFT/RL/combos), data source, infra, eval, gaps",
    "Operator Analysis — per-operator optimality, techniques, is the trace optimal, NPU status",
    "Success & Failure Modes — what works / what fails and why",
    "Bottlenecks & LHF — ranked actions (Priority = Impact / Effort)",
]:
    d(r, 1, t); r += 1
ws.sheet_view.showGridLines = False

# ============ 2. Results & SOTA ============
ws = wb.create_sheet("Results & SOTA")
add_table(ws,
    ["Approach / Config", "Team / Org", "Train/Free", "Model", "Scaffold / Method", "Target HW",
     "Scope (set, n)", "Correctness", "Strict-pass", "fast@1.5", "Best Speedup", "Geomean Speedup",
     "Can We Surpass? / Leader", "Status", "Verified", "Source / Evidence", "Date"],
    [
     ["Our training-free (Opus@xhigh, conv)", "Our team", "Training-free", "Claude Opus",
      "GEAK + conv template + RAG", "NPU(target)/GPU", "conv probe (1,17,10,100), n=4",
      1.00, 1.00, 0.75, 1.73, None, "Us", "Active", "Yes", "results/geak_conv_probe_xhigh/", "2026-06-04"],
     ["Our training-free (Opus, GEMM)", "Our team", "Training-free", "Claude Opus", "GEAK + matmul template",
      "GPU", "hard GEMM subset, n=5", 1.00, 1.00, 1.00, 5.47, None, "Us lead on hard ops", "Active", "Yes",
      "baseline_8b/COMPARISON.md", "2026-06-04"],
     ["Our training-free (Opus rescue, all100)", "Our team", "Training-free", "Claude Opus", "GEAK loop",
      "GPU", "KernelBench L2, n=100", 1.00, None, None, None, 2.66, "Us", "Active", "Partial",
      "results/all100/summary.md", "2026-05-29"],
     ["DR.Kernel 8B RL (best trained / SOTA)", "HKUST-NLP", "Training", "DR.Kernel-8B (Qwen3)",
      "SFT cold-start + TRLOO+MRS+PR+PRS RL", "GPU/NPU", "KernelBench L2, n=100", 0.60, None, 0.10, 1.16, None,
      "We beat on hard subset", "Parked", "Yes", "baseline_8b/COMPARISON.md", "2026-05-21"],
     ["ByteDance CUDA Agent", "ByteDance Seed", "Training", "23B / 230B MoE",
      "hard-coded scaffold + robust reward", "GPU (CUDA)", "their report", "high (96.8% faster-rate)", None, None,
      None, None, "Hard on scale; maybe on cost/design", "Reference", "No", "arXiv:2602.24286", "2026-06-16"],
     ["AMD GEAK (method)", "AMD", "Training-free", "uses closed LLM", "Gen-Eval-Reflect-Optimize + knowledge inj",
      "GPU (Triton)", "their report", "8.7%->20.1% acc", None, None, None, None, "Shared method we adopt",
      "Adopted", "No", "arXiv:2507.23194", "2026-06-16"],
     ["No-scaffold baseline", "Our team", "Training-free", "Opus single-chain", "none", "GPU",
      "KernelBench L2, n=100", 0.16, 0.16, None, None, None, "baseline", "Reference", "Yes",
      "results/all100_newstd/", "2026-05"],
    ],
    freeze="B2", numfmt={8: "0.0%", 9: "0.0%", 10: "0.0%", 11: '0.00"x"', 12: '0.00"x"'},
    dvmap={3: "train", 14: "status", 15: "verified"}, status_cols=[14], scale_cols=[8, 10])

# ============ 3. Methods & Experiments ============
ws = wb.create_sheet("Methods & Experiments")
add_table(ws,
    ["Method / Combo", "Tried?", "Base Model", "Algorithm", "Data Source (+iterated?)", "Cards / Infra",
     "Throughput", "Loss / Reward", "Eval Result", "Status", "Low-hanging Fruit?", "Source / Evidence", "Notes"],
    [
     ["SFT cold-start", "Yes", "Qwen3-8B-Base", "SFT (multi-turn)",
      "drkernel-coldstart-8k (~8k; ByteDance+KernelBench); iterated: No", "8 GPU, SP=4, bf16", "~1-2 days (est)",
      "(not logged here)", "feeds RL", "Done", "No", "hf:hkust-nlp/drkernel-8b-coldstart",
      "single cold-start ckpt; no SFT-trace iteration loop found"],
     ["SFT + RL (TRLOO+MRS+PR+PRS)", "Yes", "drkernel-8b-coldstart", "TRLOO + MRS + PR + PRS",
      "cuda_llm_rl_thinking (399M); val 96K", "8 GPU (4 eval+4 train), VERL+Ray", "~26-27 min/step",
      "reward peak 0.49; policy_loss 0.02-0.88 noisy", "0.60 corr / 0.10 fast@1.5", "Parked", "No",
      "COMPARISON.md, monitor_20260521T041032Z.out", "central bottleneck = fast@1.5 plateau"],
     ["SFT + GRPO", "Planned", "drkernel-8b-coldstart", "GRPO (implemented fallback)", "same RL data", "—", "—",
      "—", "—", "Not started", "Yes", "README (algo notes)", "cheap ablation vs TRLOO"],
     ["RL without SFT cold-start", "No", "Qwen3-8B-Base", "(any RL)", "RL data", "—", "—", "—", "—",
      "Not started", "Yes", "—", "untested ablation — directly answers an open question"],
     ["Prompt-tuning (vs training)", "No", "Qwen3-8B / Opus", "prompt-tuning", "n/a", "—", "—", "—", "—",
      "Not started", "Yes", "—", "no comparison run yet — user asked for this"],
     ["Training-free distill (GEAK + Opus)", "Yes", "Claude Opus (no train)", "inference-time scaffold",
      "n/a (teacher traces)", "n/a", "n/a", "n/a", "4/4 conv; beats 8B on hard subset", "Active", "—",
      "progress/2026-06-04.md", "no retrain; DAgger-style on failures"],
     ["DAgger dynamic distill (Opus on 8B-fail)", "Planned", "8B + Opus teacher", "imitation on failures",
      "harvest Opus traces", "—", "—", "—", "—", "Not started", "Yes", "proposal/dynamic_distill.md",
      "only teach on student failure cases"],
    ],
    freeze="A2", dvmap={2: "tried", 10: "status", 11: "yn"}, status_cols=[10])

# ============ 4. Operator Analysis ============
ws = wb.create_sheet("Operator Analysis")
add_table(ws,
    ["Operator", "Problem id(s)", "Best Closed-Model Impl (link)", "Opt Techniques", "Best Speedup",
     "Theoretical Headroom", "Trace Optimal?", "Training-free Sample", "Training Sample", "NPU Status", "Next Step"],
    [
     ["Conv2D (+ReLU/BiasAdd)", "1, 17", "results/geak_conv_probe_xhigh/transcripts/",
      "im2col -> tl.dot, tf32 pre-round, autotune", 1.73, "near cuDNN, small headroom", "Partial",
      "transcripts/1_*.json", "(8B failed)", "pass (GPU); NPU TBD", "profile tail; try wgmma"],
     ["ConvTranspose3d (+Clamp/Div)", "100", "_recovered/recovered_100_c2_ConvTranspose3d.py",
      "im2col, tl.dot", 0.44, "large headroom (still <1x)", "No", "recovered_100_c2", "(8B failed)",
      "fail / hard", "rework gather; tune tiling"],
     ["GEMM / Matmul (+epilogue)", "12, 76, 99", "baseline_8b/COMPARISON.md",
      "tl.dot, fused epilogue, autotune", 5.47, "likely near-optimal", "Partial", "(GEMM transcripts)",
      "0/3 (8B)", "n/a", "confirm vs cuBLAS roofline"],
    ],
    freeze="B2", numfmt={5: '0.00"x"'}, dvmap={7: "yn"})

# ============ 5. Success & Failure Modes ============
ws = wb.create_sheet("Success & Failure Modes")
add_table(ws,
    ["Mode", "Type", "Description", "Models / Configs", "Trigger / Operator", "Frequency", "Root Cause",
     "Mitigation", "Status", "Source / Evidence", "Owner"],
    [
     ["Wall-A: torch-crutch relapse", "Failure", "model falls back to torch.* on complex fused chains",
      "Opus medium; 8B", "fused conv chains (17,10)", "common at medium", "insufficient reasoning budget",
      "raise effort to xhigh", "Done", "progress/2026-06-03.md", "yubaifeng"],
     ["Wall-B: conv-from-scratch tarpit", "Failure", "generation stalls (~0.3 ch/s), times out without template",
      "Opus (no template)", "conv math from scratch", "common", "hard to derive im2col cold",
      "inject conv template (RAG)", "Done", "progress/2026-06-03.md", "yubaifeng"],
     ["Decoy / reward-hack", "Failure", "passes loose gate via torch fallback / tolerance gaming",
      "8B rollouts (4-9%)", "any", "rare (gate catches)", "reward exploit",
      "strict AST gate + profiler corroboration", "Done", "hack_probe/REPORT.md", "yubaifeng"],
     ["fast@1.5 plateau", "Failure", "correct but rarely >=1.5x even after 3 turns", "DR.Kernel 8B", "all ops",
      "persistent (~10%)", "weak optimization skill", "distill Opus speed traces", "Open", "COMPARISON.md", "team"],
     ["tf32 + autotune recipe", "Success", "tl.dot + autotune + tf32 pre-round -> beats cuDNN", "Opus@xhigh",
      "Conv2D / GEMM", "reliable", "tensor-core utilization", "reuse as template", "Active",
      "progress/2026-06-04.md", "yubaifeng"],
     ["One-shot ConvT3d @ xhigh", "Success", "correct on first generation (c0)", "Opus@xhigh+template",
      "ConvTranspose3d", "observed", "template + deep reasoning", "keep template + xhigh", "Active",
      "results/geak_conv_probe_xhigh/", "yubaifeng"],
    ],
    freeze="B2", dvmap={2: "type", 9: "status"}, type_cols=[2], status_cols=[9])

# ============ 6. Bottlenecks & LHF ============
ws = wb.create_sheet("Bottlenecks & LHF")
def prio(n):
    return (f'=IFERROR((IF(D{n}="H",3,IF(D{n}="M",2,IF(D{n}="L",1,""))))'
            f'/(IF(E{n}="H",3,IF(E{n}="M",2,IF(E{n}="L",1,"")))),"")')
add_table(ws,
    ["Item", "Category", "Linked Failure-Mode", "Impact", "Effort", "Priority", "Hypothesis / Action",
     "Owner", "Status", "Target Date", "Link"],
    [
     ["Fix 8B fast@1.5 plateau via distilled Opus speed-traces", "Training", "fast@1.5 plateau", "H", "M",
      prio(2), "harvest Opus optimize-phase traces; SFT/RL on them", "team", "Not started", "2026-07", "COMPARISON.md"],
     ["Triage 139 NPU convs by topology", "NPU-transfer", "Wall-B", "H", "M", prio(3),
      "cluster failing convs; build template per family", "China verifier", "Not started", "2026-07",
      "data/drkernel_python_conv_not_pass/"],
     ["Run RL-without-SFT ablation", "Algorithm", "—", "M", "L", prio(4),
      "launch RL from base; compare convergence vs cold-start", "team", "Not started", "2026-07", "run_8b_rl_*.sh"],
     ["Prompt-tuning vs training comparison", "Algorithm", "—", "M", "L", prio(5),
      "add prompt-tuning arm to eval to answer open question", "team", "Not started", "2026-07", "—"],
     ["Auto-sync Results from results.jsonl", "Infra", "—", "M", "L", prio(6),
      "small script to regen metric tabs from repo", "yubaifeng", "Not started", "2026-07", "distill/results/"],
    ],
    freeze="A2", numfmt={6: "0.00"}, dvmap={4: "hml", 5: "hml", 9: "status"},
    hml_cols=[4, 5], status_cols=[9])

wb.save(OUT)
print("saved", OUT, "| sheets:", wb.sheetnames)
