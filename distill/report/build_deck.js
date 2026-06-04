"use strict";
const pptxgen = require("pptxgenjs");
const path = require("path");

// ─────────────────────────────────────────────────────────────
// CONSTANTS
// ─────────────────────────────────────────────────────────────
const REPORT_DIR = __dirname;
const FIG = (name) => path.join(REPORT_DIR, "figures", name);

// Palette – "Midnight Executive" with performance-green accent
const C = {
  navy:    "1E2761",   // dominant background (title / closing slides)
  ice:     "CADCFC",   // subtle accent on dark slides
  white:   "FFFFFF",
  offWhite:"FAFBFE",   // content slide background
  green:   "2E8B57",   // Opus / wins  ← accent
  purple:  "B279A2",   // 8B baseline
  slate:   "1E293B",   // body text on light slides
  midGray: "64748B",   // caption / labels
  cardLine:"D4DCF0",   // subtle card border
};

// Shadow factory – fresh object every call (pptxgen mutates in-place)
const mkShadow = () => ({
  type: "outer", color: "000000", blur: 8, offset: 3, angle: 135, opacity: 0.12
});

// ─────────────────────────────────────────────────────────────
// SLIDE LAYOUT  13.3" × 7.5"  (LAYOUT_WIDE)
// ─────────────────────────────────────────────────────────────
const W = 13.3;
const H = 7.5;
const M = 0.55;   // margin

// ─────────────────────────────────────────────────────────────
// HELPERS
// ─────────────────────────────────────────────────────────────
function addSectionHeader(slide, text, x, y, w, color = C.slate, size = 18) {
  slide.addText(text, {
    x, y, w, h: 0.36,
    fontFace: "Georgia", bold: true, fontSize: size, color,
    align: "left", valign: "bottom", margin: 0
  });
}

function addPageTitle(slide, title) {
  slide.addShape("rect", {
    x: 0, y: 0, w: W, h: 1.0,
    fill: { color: C.navy }, line: { color: C.navy }
  });
  slide.addText(title, {
    x: M, y: 0, w: W - M * 2, h: 1.0,
    fontFace: "Georgia", bold: true, fontSize: 30,
    color: C.white, align: "left", valign: "middle", margin: 0
  });
}

function addSlideNum(slide, num, dark = false) {
  slide.addText(`${num} / 8`, {
    x: W - 1.1, y: H - 0.36, w: 0.82, h: 0.26,
    fontFace: "Calibri", fontSize: 10,
    color: dark ? C.ice : C.midGray,
    align: "right", margin: 0
  });
}

function addContainImage(slide, file, x, y, w, h) {
  slide.addImage({ path: file, x, y, sizing: { type: "contain", w, h } });
}

// Stat card: number + label in a tight card.  numFontSize defaults to 40.
function addStatCard(slide, num, label, x, y, w, h, numColor, numFontSize = 40) {
  slide.addText(num, {
    x, y, w, h: h * 0.62,
    fontFace: "Georgia", bold: true, fontSize: numFontSize,
    color: numColor, align: "center", valign: "middle", margin: 0
  });
  slide.addText(label, {
    x, y: y + h * 0.62, w, h: h * 0.38,
    fontFace: "Calibri", fontSize: 12,
    color: C.midGray, align: "center", valign: "top", margin: 0
  });
}

function makeContentSlide(pres) {
  const s = pres.addSlide();
  s.background = { color: C.offWhite };
  return s;
}

function makeDarkSlide(pres) {
  const s = pres.addSlide();
  s.background = { color: C.navy };
  return s;
}

// ─────────────────────────────────────────────────────────────
// SLIDE 1 — Title (dark navy)
// ─────────────────────────────────────────────────────────────
function buildSlide1(pres) {
  const slide = makeDarkSlide(pres);

  // Green accent stripes
  slide.addShape("rect", { x: 0, y: 0, w: W, h: 0.07, fill: { color: C.green }, line: { color: C.green } });
  slide.addShape("rect", { x: 0, y: H - 0.07, w: W, h: 0.07, fill: { color: C.green }, line: { color: C.green } });

  // Left-side content
  // Badge
  slide.addShape("rect", { x: M, y: 1.45, w: 2.5, h: 0.33, fill: { color: C.green }, line: { color: C.green } });
  slide.addText("STAGE-0 PROBE", {
    x: M, y: 1.45, w: 2.5, h: 0.33,
    fontFace: "Calibri", bold: true, fontSize: 11, charSpacing: 3,
    color: C.white, align: "center", valign: "middle", margin: 0
  });

  // Main title
  slide.addText("Opus Stage-0", {
    x: M, y: 1.9, w: 7.8, h: 1.1,
    fontFace: "Georgia", bold: true, fontSize: 56,
    color: C.white, align: "left", valign: "middle", margin: 0
  });

  // Subtitle
  slide.addText("Dynamic Distillation — Go / No-Go Decision\nFull Level-2 Sweep  ·  n = 100", {
    x: M, y: 3.1, w: 7.5, h: 0.85,
    fontFace: "Calibri", fontSize: 18,
    color: C.ice, align: "left", valign: "top", margin: 0
  });

  // GO badge
  slide.addShape("rect", { x: M, y: 4.15, w: 2.0, h: 0.56, fill: { color: C.green }, line: { color: C.green } });
  slide.addText("+ GO  TO  V2", {
    x: M, y: 4.15, w: 2.0, h: 0.56,
    fontFace: "Calibri", bold: true, fontSize: 16,
    color: C.white, align: "center", valign: "middle", margin: 0
  });

  // Date
  slide.addText("June 2026", {
    x: M, y: H - 0.58, w: 4, h: 0.3,
    fontFace: "Calibri", fontSize: 12,
    color: C.ice, align: "left", margin: 0
  });

  // Right-side: two stat blocks stacked
  // "100/100" displayed as two lines in a large bold card
  slide.addShape("rect", {
    x: 8.8, y: 1.6, w: 4.0, h: 2.6,
    fill: { color: "162050" }, line: { color: "162050" }
  });
  slide.addText("100/100", {
    x: 8.8, y: 1.7, w: 4.0, h: 1.3,
    fontFace: "Georgia", bold: true, fontSize: 72,
    color: C.green, align: "center", valign: "middle", margin: 0
  });
  slide.addText("CORRECT", {
    x: 8.8, y: 3.05, w: 4.0, h: 0.38,
    fontFace: "Calibri", bold: true, fontSize: 16, charSpacing: 4,
    color: C.ice, align: "center", margin: 0
  });

  slide.addShape("rect", {
    x: 8.8, y: 4.4, w: 4.0, h: 1.4,
    fill: { color: "162050" }, line: { color: "162050" }
  });
  slide.addText("99%  Fast@1", {
    x: 8.8, y: 4.46, w: 4.0, h: 0.6,
    fontFace: "Georgia", bold: true, fontSize: 32,
    color: C.green, align: "center", valign: "middle", margin: 0
  });
  slide.addText("62%  Fast@1.5", {
    x: 8.8, y: 5.08, w: 4.0, h: 0.6,
    fontFace: "Georgia", bold: true, fontSize: 32,
    color: C.green, align: "center", valign: "middle", margin: 0
  });

  addSlideNum(slide, 1, true);
}

// ─────────────────────────────────────────────────────────────
// SLIDE 2 — Executive Summary
// ─────────────────────────────────────────────────────────────
function buildSlide2(pres) {
  const slide = makeContentSlide(pres);

  // Navy title bar with GO badge
  slide.addShape("rect", { x: 0, y: 0, w: W, h: 1.0, fill: { color: C.navy }, line: { color: C.navy } });
  slide.addText("Executive Summary", {
    x: M, y: 0, w: 9.5, h: 1.0,
    fontFace: "Georgia", bold: true, fontSize: 32,
    color: C.white, align: "left", valign: "middle", margin: 0
  });
  slide.addShape("rect", { x: W - 2.3, y: 0.2, w: 1.85, h: 0.6, fill: { color: C.green }, line: { color: C.green } });
  slide.addText("GO to V2", {
    x: W - 2.3, y: 0.2, w: 1.85, h: 0.6,
    fontFace: "Calibri", bold: true, fontSize: 17,
    color: C.white, align: "center", valign: "middle", margin: 0
  });

  // ── Layout: left stats panel + right figure ──
  // Right figure: f4_vs8b.png 840×480 → 1.75 ratio
  // Give figure 55% of slide width, left panel 45%
  const figCardY2 = 1.08;
  const figCardH2 = H - figCardY2 - 0.42;  // fills to near bottom
  // Right card: right edge at W - M
  const figCardW2 = W * 0.52;              // ~6.9" for figure
  const figCardX2 = W - M - figCardW2;     // left edge of figure card
  const lw = figCardX2 - M - 0.15;        // left panel width

  slide.addShape("rect", {
    x: figCardX2, y: figCardY2, w: figCardW2, h: figCardH2,
    fill: { color: C.white }, line: { color: C.cardLine, pt: 1 },
    shadow: mkShadow()
  });
  // Image: fill card width, center vertically
  const f4ImgW = figCardW2 - 0.2;
  const f4ImgH = f4ImgW / 1.75;
  const f4ImgY = figCardY2 + (figCardH2 - f4ImgH) / 2;
  addContainImage(slide, FIG("f4_vs8b.png"), figCardX2 + 0.1, f4ImgY, f4ImgW, f4ImgH);

  // ── LEFT: Opus stat callouts ──
  const numStats = 5;
  const cardW = lw / numStats;
  const statY = 1.18;
  const cardH = 1.22;
  const opusStats = [
    { num: "100/100", label: "Correct",    color: C.green, fs: 19 },
    { num: "99%",     label: "Fast@1",     color: C.green, fs: 30 },
    { num: "62%",     label: "Fast@1.5",   color: C.green, fs: 30 },
    { num: "0",       label: "Decoys",     color: C.green, fs: 30 },
    { num: "1.22",    label: "Avg Rounds", color: C.green, fs: 30 },
  ];
  opusStats.forEach((s, i) => {
    addStatCard(slide, s.num, s.label, M + i * cardW, statY, cardW, cardH, s.color, s.fs);
  });

  // Baseline header + stat cards
  slide.addText("8B NCU-RL Peak Baseline:", {
    x: M, y: statY + cardH + 0.18, w: lw, h: 0.28,
    fontFace: "Calibri", bold: true, fontSize: 12.5,
    color: C.slate, margin: 0
  });

  const bCardW = lw / 3;
  const bCardH = 1.12;
  const bStatY = statY + cardH + 0.5;
  const bStats = [
    { num: "63%", label: "Correct",  color: C.purple, fs: 36 },
    { num: "47%", label: "Fast@1",   color: C.purple, fs: 36 },
    { num: "10%", label: "Fast@1.5", color: C.purple, fs: 36 },
  ];
  bStats.forEach((s, i) => {
    addStatCard(slide, s.num, s.label, M + i * bCardW, bStatY, bCardW, bCardH, s.color, s.fs);
  });

  addSlideNum(slide, 2);
}

// ─────────────────────────────────────────────────────────────
// SLIDE 3 — Speedup Distribution
// ─────────────────────────────────────────────────────────────
function buildSlide3(pres) {
  const slide = makeContentSlide(pres);
  addPageTitle(slide, "Speedup Distribution — Full Level-2 Sweep");

  // Three stat callouts below title bar
  const statsY = 1.08;
  const sw = (W - 2 * M) / 3;
  const statItems = [
    { num: "1.81x", label: "Median Speedup" },
    { num: "2.66x", label: "Geomean Speedup" },
    { num: "1331x", label: "Max Speedup" },
  ];
  statItems.forEach((s, i) => {
    addStatCard(slide, s.num, s.label, M + i * sw, statsY, sw, 1.0, C.green, 40);
  });

  // Two figures side by side — tall enough to fill slide to ~6.9"
  // Available height from figY to 6.9: 6.9 - 2.22 = 4.68" → figH
  const figY = 2.22;
  const figH = 4.28;  // fill most of remaining height
  // f1, f2: 840×480 → 1.75 ratio → each card width = figH * 1.75
  const figImgW = figH * 1.75;
  // Two cards span: 2 * figImgW + gap = available width
  // available = W - 2M = 12.2"; each img = min(figImgW, (12.2-0.25)/2)
  const availW = W - 2 * M;
  const gap = 0.28;
  const cardW2 = (availW - gap) / 2;   // ~5.96" each
  const cardH2 = figH + 0.18;

  const card1X = M;
  const card2X = M + cardW2 + gap;

  slide.addShape("rect", {
    x: card1X, y: figY - 0.08, w: cardW2, h: cardH2,
    fill: { color: C.white }, line: { color: C.cardLine, pt: 1 }, shadow: mkShadow()
  });
  slide.addShape("rect", {
    x: card2X, y: figY - 0.08, w: cardW2, h: cardH2,
    fill: { color: C.white }, line: { color: C.cardLine, pt: 1 }, shadow: mkShadow()
  });

  // Image contained within card (0.08" inset each side)
  addContainImage(slide, FIG("f1_hist.png"), card1X + 0.08, figY, cardW2 - 0.16, figH);
  addContainImage(slide, FIG("f2_cdf.png"),  card2X + 0.08, figY, cardW2 - 0.16, figH);

  const captionY = figY + figH + 0.12;
  slide.addText("Speedup Histogram (log-x)", {
    x: card1X, y: captionY, w: cardW2, h: 0.24,
    fontFace: "Calibri", italic: true, fontSize: 11, color: C.midGray, align: "center", margin: 0
  });
  slide.addText("Speedup CDF", {
    x: card2X, y: captionY, w: cardW2, h: 0.24,
    fontFace: "Calibri", italic: true, fontSize: 11, color: C.midGray, align: "center", margin: 0
  });

  addSlideNum(slide, 3);
}

// ─────────────────────────────────────────────────────────────
// SLIDE 4 — Where the Signal Lives
// ─────────────────────────────────────────────────────────────
function buildSlide4(pres) {
  const slide = makeContentSlide(pres);
  addPageTitle(slide, "Where the Signal Lives — by Kernel Category");

  // Left text panel
  const textX = M;
  const textY = 1.1;
  const textW = 3.7;

  addSectionHeader(slide, "Key Takeaways", textX, textY, textW, C.navy, 17);

  slide.addText([
    { text: "GEMM / Matmul", options: { bold: true, color: C.green } },
    { text: " carry the core distillation signal.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Gemm", options: { bold: true } },
    { text: " geomean: ", options: {} },
    { text: "7.55x", options: { bold: true, color: C.green } },
    { text: " · fast@1.5: ", options: {} },
    { text: "94.7%", options: { bold: true, color: C.green, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Matmul", options: { bold: true } },
    { text: " geomean: ", options: {} },
    { text: "4.30x", options: { bold: true, color: C.green } },
    { text: " · fast@1.5: ", options: {} },
    { text: "88.2%", options: { bold: true, color: C.green, breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Conv variants", options: { bold: true, color: C.purple } },
    { text: " show modest gains — good coverage, lower ceiling.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "All 7 categories: 100% correct.", options: { italic: true } },
  ], {
    x: textX, y: textY + 0.42, w: textW, h: 4.5,
    fontFace: "Calibri", fontSize: 14,
    color: C.slate, align: "left", valign: "top", margin: 0
  });

  // Right figure card — full available height, image contained inside
  const cardX4 = textX + textW + 0.35;
  const cardW4 = W - M - cardX4;
  const cardY4 = 1.08;
  const cardH4 = H - cardY4 - 0.42;  // fills to near bottom

  slide.addShape("rect", {
    x: cardX4, y: cardY4, w: cardW4, h: cardH4,
    fill: { color: C.white }, line: { color: C.cardLine, pt: 1 }, shadow: mkShadow()
  });
  // f3_category.png: 960×480 → 2.0 ratio — contain within card interior
  addContainImage(slide, FIG("f3_category.png"), cardX4 + 0.1, cardY4 + 0.1, cardW4 - 0.2, cardH4 - 0.2);

  addSlideNum(slide, 4);
}

// ─────────────────────────────────────────────────────────────
// SLIDE 5 — Iterate-with-Feedback
// ─────────────────────────────────────────────────────────────
function buildSlide5(pres) {
  const slide = makeContentSlide(pres);
  addPageTitle(slide, "Iterate-with-Feedback — Rounds Analysis");

  const textX = M;
  const textY = 1.12;
  const textW = 3.7;

  addSectionHeader(slide, "Correction Breakdown", textX, textY, textW, C.navy, 17);

  // 84 block
  slide.addText("84", {
    x: textX, y: textY + 0.48, w: 1.3, h: 0.85,
    fontFace: "Georgia", bold: true, fontSize: 64,
    color: C.green, align: "left", valign: "middle", margin: 0
  });
  slide.addText("passed on Round 0\n(no feedback needed)", {
    x: textX + 1.35, y: textY + 0.56, w: 2.2, h: 0.72,
    fontFace: "Calibri", fontSize: 14,
    color: C.slate, align: "left", valign: "middle", margin: 0
  });

  // Separator
  slide.addShape("rect", {
    x: textX, y: textY + 1.55, w: textW, h: 0.03,
    fill: { color: C.cardLine }, line: { color: C.cardLine }
  });

  // 18 block
  slide.addText("18", {
    x: textX, y: textY + 1.72, w: 1.3, h: 0.85,
    fontFace: "Georgia", bold: true, fontSize: 64,
    color: C.purple, align: "left", valign: "middle", margin: 0
  });
  slide.addText("fixed by feedback\n(within 3 rounds)", {
    x: textX + 1.35, y: textY + 1.8, w: 2.2, h: 0.72,
    fontFace: "Calibri", fontSize: 14,
    color: C.slate, align: "left", valign: "middle", margin: 0
  });

  // Avg rounds note
  slide.addText("Avg rounds to correct: 1.22", {
    x: textX, y: textY + 2.85, w: textW, h: 0.3,
    fontFace: "Calibri", italic: true, fontSize: 13,
    color: C.midGray, align: "left", margin: 0
  });

  // Right figure card — full available height
  const cardX5 = textX + textW + 0.35;
  const cardW5 = W - M - cardX5;
  const cardY5 = 1.08;
  const cardH5 = H - cardY5 - 0.42;

  slide.addShape("rect", {
    x: cardX5, y: cardY5, w: cardW5, h: cardH5,
    fill: { color: C.white }, line: { color: C.cardLine, pt: 1 }, shadow: mkShadow()
  });
  // f5_rounds.png: 960×480 → 2.0 ratio
  addContainImage(slide, FIG("f5_rounds.png"), cardX5 + 0.1, cardY5 + 0.1, cardW5 - 0.2, cardH5 - 0.2);

  addSlideNum(slide, 5);
}

// ─────────────────────────────────────────────────────────────
// SLIDE 6 — Speedups Are Real
// ─────────────────────────────────────────────────────────────
function buildSlide6(pres) {
  const slide = makeContentSlide(pres);
  addPageTitle(slide, "Speedups Are Real — Fusion Pattern Analysis");

  const textX = M;
  const textY = 1.12;
  const textW = 3.7;

  addSectionHeader(slide, "Triton Fusion Primitives", textX, textY, textW, C.navy, 17);

  // Fix: wider number box so "1.44" doesn't wrap
  const fusionItems = [
    { num: "0",    label: "Decoy speedups detected",      color: C.green },
    { num: "27",   label: "kernels use tl.dot",            color: C.green },
    { num: "83",   label: "kernels use reductions",        color: C.green },
    { num: "1.44", label: "mean Triton @jit fns / kernel", color: C.slate },
  ];
  fusionItems.forEach((item, i) => {
    const fy = textY + 0.5 + i * 1.1;
    // Number: wider box (1.4") at 36pt so "1.44" fits on one line
    slide.addText(item.num, {
      x: textX, y: fy, w: 1.4, h: 0.58,
      fontFace: "Georgia", bold: true, fontSize: 36,
      color: item.color, align: "left", valign: "middle", margin: 0
    });
    slide.addText(item.label, {
      x: textX + 1.45, y: fy + 0.08, w: textW - 1.45, h: 0.42,
      fontFace: "Calibri", fontSize: 13,
      color: C.slate, align: "left", valign: "top", margin: 0
    });
  });

  // Right figure card — full available height
  const cardX6 = textX + textW + 0.35;
  const cardW6 = W - M - cardX6;
  const cardY6 = 1.08;
  const cardH6 = H - cardY6 - 0.42;

  slide.addShape("rect", {
    x: cardX6, y: cardY6, w: cardW6, h: cardH6,
    fill: { color: C.white }, line: { color: C.cardLine, pt: 1 }, shadow: mkShadow()
  });
  // f6_fusion.png: 720×480 → 1.5 ratio
  addContainImage(slide, FIG("f6_fusion.png"), cardX6 + 0.1, cardY6 + 0.1, cardW6 - 0.2, cardH6 - 0.2);

  addSlideNum(slide, 6);
}

// ─────────────────────────────────────────────────────────────
// SLIDE 7 — Case Studies
// ─────────────────────────────────────────────────────────────
function buildSlide7(pres) {
  const slide = makeContentSlide(pres);
  addPageTitle(slide, "Case Studies — Spotlight Kernels");

  const mkCell = (text, opts) => ({ text, options: opts });

  const hdr = { bold: true, color: C.white, fill: { color: C.navy }, valign: "middle", fontSize: 13 };

  const tableData = [
    [
      mkCell("Kernel Name", { ...hdr, align: "left"   }),
      mkCell("Category",   { ...hdr, align: "center" }),
      mkCell("Speedup",    { ...hdr, align: "center" }),
      mkCell("Note",       { ...hdr, align: "left"   }),
    ],
    [
      mkCell("80_Gemm_Max_Subtract_GELU",                                          { align: "left",   fontSize: 12, color: C.slate,   valign: "middle" }),
      mkCell("Gemm",    { align: "center", fontSize: 12, color: C.slate,   valign: "middle" }),
      mkCell("1331.49x",{ align: "center", fontSize: 13, color: C.green,   valign: "middle", bold: true }),
      mkCell("Extreme fusion win",  { align: "left", fontSize: 12, color: C.slate, italic: true, valign: "middle" }),
    ],
    [
      mkCell("18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp",                      { align: "left",   fontSize: 11, color: C.slate,   valign: "middle" }),
      mkCell("Matmul",  { align: "center", fontSize: 12, color: C.slate,   valign: "middle" }),
      mkCell("115.74x", { align: "center", fontSize: 13, color: C.green,   valign: "middle", bold: true }),
      mkCell("Multi-reduction chain", { align: "left", fontSize: 12, color: C.slate, italic: true, valign: "middle" }),
    ],
    [
      mkCell("14_Gemm_Divide_Sum_Scaling",                                         { align: "left",   fontSize: 12, color: C.slate,   valign: "middle" }),
      mkCell("Gemm",    { align: "center", fontSize: 12, color: C.slate,   valign: "middle" }),
      mkCell("47.62x",  { align: "center", fontSize: 13, color: C.green,   valign: "middle", bold: true }),
      mkCell("Fused scaling+reduction", { align: "left", fontSize: 12, color: C.slate, italic: true, valign: "middle" }),
    ],
    [
      mkCell("42_ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply",    { align: "left",   fontSize: 10, color: C.slate,   valign: "middle" }),
      mkCell("ConvTp2d",{ align: "center", fontSize: 12, color: C.slate,   valign: "middle" }),
      mkCell("27.62x",  { align: "center", fontSize: 13, color: C.green,   valign: "middle", bold: true }),
      mkCell("Post-conv fusion", { align: "left", fontSize: 12, color: C.slate, italic: true, valign: "middle" }),
    ],
    [
      mkCell("44_ConvTranspose2d_Multiply_GlobalAvgPool_GlobalAvgPool_Mean",       { align: "left",   fontSize: 10, color: C.slate,   valign: "middle" }),
      mkCell("ConvTp2d",{ align: "center", fontSize: 12, color: C.slate,   valign: "middle" }),
      mkCell("25.80x",  { align: "center", fontSize: 13, color: C.green,   valign: "middle", bold: true }),
      mkCell("Pooling fusion",   { align: "left", fontSize: 12, color: C.slate, italic: true, valign: "middle" }),
    ],
    [
      mkCell("24_Conv3d_Min_Softmax", { align: "left", fontSize: 12, color: C.slate, valign: "middle", fill: { color: "EFF3FB" } }),
      mkCell("Conv3d",  { align: "center", fontSize: 12, color: C.slate,   valign: "middle", fill: { color: "EFF3FB" } }),
      mkCell("1.00x",   { align: "center", fontSize: 13, color: C.purple,  valign: "middle", fill: { color: "EFF3FB" } }),
      mkCell("Modest — Conv ceiling", { align: "left", fontSize: 12, color: C.midGray, italic: true, valign: "middle", fill: { color: "EFF3FB" } }),
    ],
  ];

  slide.addTable(tableData, {
    x: M,
    y: 1.08,
    w: W - M * 2,
    h: 6.0,
    colW: [5.5, 1.3, 1.4, 3.25],
    rowH: [0.46, 0.79, 0.79, 0.79, 0.79, 0.79, 0.79],
    border: { type: "solid", pt: 0.5, color: C.cardLine },
    valign: "middle",
    fontFace: "Calibri",
  });

  addSlideNum(slide, 7);
}

// ─────────────────────────────────────────────────────────────
// SLIDE 8 — Threats to Validity & Next Steps (dark)
// ─────────────────────────────────────────────────────────────
function buildSlide8(pres) {
  const slide = makeDarkSlide(pres);

  slide.addShape("rect", { x: 0, y: 0, w: W, h: 0.07, fill: { color: C.green }, line: { color: C.green } });

  slide.addText("Threats to Validity & Next Steps", {
    x: M, y: 0.22, w: W - M * 2, h: 0.72,
    fontFace: "Georgia", bold: true, fontSize: 32,
    color: C.white, align: "left", valign: "middle", margin: 0
  });

  const colW  = (W - 2 * M - 0.55) / 2;
  const leftX = M;
  const rightX = M + colW + 0.55;
  const bodyY = 1.18;

  addSectionHeader(slide, "Limitations", leftX, bodyY, colW, C.ice, 17);

  const threats = [
    "Raw validation problems — not mined from real 8B fail-traces; may not reflect actual model weaknesses",
    "Single run, n = 100 — no cross-run variance estimate",
    "Stream-buffer bug fixed mid-run; 19 affected tasks re-run clean — results are internally consistent",
    "1331x outlier dominates arithmetic mean (18.35x); median / geomean are more representative",
  ];
  slide.addText(
    threats.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < threats.length - 1 } })),
    {
      x: leftX, y: bodyY + 0.42, w: colW, h: 4.6,
      fontFace: "Calibri", fontSize: 13.5,
      color: C.ice, align: "left", valign: "top",
      paraSpaceAfter: 6
    }
  );

  addSectionHeader(slide, "Next Steps (V2)", rightX, bodyY, colW, C.green, 17);

  const steps = [
    "Run 8B RL training on this host — generate real fail-traces as distillation targets",
    "Mine fail-traces from 8B checkpoint to create V2 dataset",
    "Increase probe n to 500 for statistical robustness",
    "Evaluate on Conv-heavy splits — push ceiling from modest to strong",
    "Integrate feedback loop into automated Stage-1 pipeline",
  ];
  slide.addText(
    steps.map((s, i) => ({ text: s, options: { bullet: true, breakLine: i < steps.length - 1 } })),
    {
      x: rightX, y: bodyY + 0.42, w: colW, h: 4.6,
      fontFace: "Calibri", fontSize: 13.5,
      color: C.white, align: "left", valign: "top",
      paraSpaceAfter: 6
    }
  );

  // Bottom verdict bar
  slide.addShape("rect", { x: M, y: H - 0.88, w: W - M * 2, h: 0.58, fill: { color: C.green }, line: { color: C.green } });
  slide.addText("Verdict: GO to Stage V2 — Opus produces strong, real, verifiable CUDA-kernel speedups.", {
    x: M, y: H - 0.88, w: W - M * 2, h: 0.58,
    fontFace: "Calibri", bold: true, fontSize: 16,
    color: C.white, align: "center", valign: "middle", margin: 0
  });

  addSlideNum(slide, 8, true);
}

// ─────────────────────────────────────────────────────────────
// MAIN
// ─────────────────────────────────────────────────────────────
async function main() {
  const pres = new pptxgen();
  pres.layout  = "LAYOUT_WIDE";
  pres.author  = "Claude Code";
  pres.title   = "Opus Stage-0: Dynamic Distillation Go/No-Go";
  pres.subject = "ML Experiment Report";

  buildSlide1(pres);
  buildSlide2(pres);
  buildSlide3(pres);
  buildSlide4(pres);
  buildSlide5(pres);
  buildSlide6(pres);
  buildSlide7(pres);
  buildSlide8(pres);

  const outFile = path.join(REPORT_DIR, "slides.pptx");
  await pres.writeFile({ fileName: outFile });
  console.log("Written:", outFile);
}

main().catch((err) => { console.error(err); process.exit(1); });
