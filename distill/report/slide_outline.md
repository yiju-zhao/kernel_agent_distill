# Opus Stage-0 — slide outline (for the pptx skill)

## Slide 1 — Title
Opus Stage-0: dynamic distillation go/no-go · full level-2 sweep (n=100)

## Slide 2 — Executive summary (use figures/f4_vs8b.png)
- 100/100 correct · fast@1 99% · fast@1.5 62% · 0 decoys · avg 1.22 rounds
- 8B NCU-RL peak: 63% / 47% / 10%
- Recommendation: GO to Stage V2

## Slide 3 — Speedup distribution (figures/f1_hist.png, figures/f2_cdf.png)
- median 1.8131x · geomean 2.6629x · max 1331.49x

## Slide 4 — Where the signal lives (figures/f3_category.png)
- GEMM/Matmul fusions carry the distillation signal; Conv modest

## Slide 5 — Iterate-with-feedback (figures/f5_rounds.png)
- round-0 correct 84 · fixed-by-feedback 18

## Slide 6 — Speedups are real (figures/f6_fusion.png)
- 0 decoys · 27 use tl.dot · 83 use reductions

## Slide 7 — Case studies
- 80_Gemm_Max_Subtract_GELU (Gemm): 1331.49x
- 18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp (Matmul): 115.74x
- 14_Gemm_Divide_Sum_Scaling (Gemm): 47.62x
- 42_ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply (ConvTranspose2d): 27.62x
- 44_ConvTranspose2d_Multiply_GlobalAvgPool_GlobalAvgPool_Mean (ConvTranspose2d): 25.8x

## Slide 8 — Threats to validity & next steps
- raw val problems (not mined 8B fail-traces); n=100 single run
- data integrity: stream-buffer bug fixed, 19 victims re-run clean
- V2 needs real 8B fail-traces once RL training runs here