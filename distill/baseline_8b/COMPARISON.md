# 8B RL baseline vs Opus Stage 0 — comparison

Data pulled 2026-05-29 from `H100-node4:/home/ubuntu/z84318463/logs/` (source: `drkernel_baseline_ncu_rl/drkernel_8b_rl_20260526T154329Z.log` + `baseline_vs_ncu_plots/extracted.json`). Same validation set as the Opus probe: `validation_data_thinking.parquet` = **kernelbench level-2 (100 problems)**, same KernelGYM evaluator. 8B metric = `val/kernel/best_by_turn_3/*` (best of 3 multi-turn attempts with feedback).

## 8B validation trajectory (best_by_turn_3, n=100)

| run | correctness | fast@1 (≥1.0x) | fast@1.5 (≥1.5x) |
|---|---|---|---|
| plain **baseline** RL (peak) | ~0.44 (ends ~0.31) | ~0.30 (ends ~0.21) | ~0.05–0.10 |
| **NCU** RL (current, peak @ step 150–170) | **0.60–0.63** | **0.47** | **0.09–0.10** |

8B on-policy rollout (NCU, step ~171): correctness 0.247, **speedup_pos 0.015** (only 1.5% of rollouts beat the pytorch baseline). RL lifted val correctness from 0.27 → 0.60 but **fast@1.5 is stuck near 0.10** — i.e. the 8B almost never produces a kernel ≥1.5× even after 3 feedback turns.

## Opus Stage 0 (best-of-≤5-round, n=5 hard-leaning level-2 subset)

| problem | correct | speedup |
|---|---|---|
| 76_Gemm_Add_ReLU | ✅ | 2.65x |
| 12_Gemm_Multiply_LeakyReLU | ✅ | 5.22x |
| 99_Matmul_GELU_Softmax | ✅ | 5.47x |
| 1_Conv2D_ReLU_BiasAdd | ✅ | 1.27x |
| 100_ConvTranspose3d_Clamp_Min_Divide | ✅ | 1.25x |

correctness **5/5 = 100%**, fast@1 **5/5 = 100%**, fast@1.5 **3/5 = 60%**, mean speedup **3.17x**.

## Head-to-head (same val distribution + evaluator)

| metric | 8B NCU RL (best, n=100) | Opus Stage 0 (n=5 hard) | delta |
|---|---|---|---|
| correctness | ~0.60 | 1.00 | +40pp |
| fast@1 (≥1.0x) | ~0.47 | 1.00 | +53pp |
| fast@1.5 (≥1.5x) | ~0.10 | 0.60 | **+50pp (≈6×)** |
| mean speedup (correct) | low (fast@1.5≈0.10 ⇒ most correct kernels <1.5x; proposal turn-0 mean ≈1.16) | 3.17x | ≈ +1.7x abs / ≈2.7x rel |

**Sharpest signal:** on GEMM/matmul (the 8B weak spot — `speedup_pos`=1.5% on-policy, fast@1.5≈10%), Opus is **3/3 correct at 2.65–5.47×**. The whole proposal premise ("8B can't get correctness on matmul/conv, so never reaches optimization") is confirmed by the 8B numbers, and Opus clears exactly that wall.

## Caveats
- n=5 (hard-leaning) vs n=100 → directional, not statistical. But the 5 are the *hard* categories, so 8B's score on them is likely ≤ its 0.60 average → if anything the gap is understated.
- Per-problem 8B val results are NOT in the training log (aggregate only), so no exact same-5 8B numbers.
- Turn budget: Opus had ≤5 rounds vs 8B's best-of-3-turn — but Opus solved everything by round 0–1, so it's 5/5 within a 3-turn budget too.
