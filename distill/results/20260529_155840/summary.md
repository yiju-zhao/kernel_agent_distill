# Stage 0 mini-probe summary

- problems: 5
- rescue correctness rate: 5/5 = 100%  (target >= 70%)
- Fast@1 >=1.0x rate (among correct): 5/5 = 100%  (target >= 60%)
- mean speedup (among correct): 3.174x

| problem | best correct | best speedup | rounds | first-correct round |
|---|---|---|---|---|
| 76_Gemm_Add_ReLU | True | 2.651x | 2 | 1 |
| 12_Gemm_Multiply_LeakyReLU | True | 5.221x | 2 | 1 |
| 99_Matmul_GELU_Softmax | True | 5.472x | 2 | 1 |
| 1_Conv2D_ReLU_BiasAdd | True | 1.274x | 1 | 0 |
| 100_ConvTranspose3d_Clamp_Min_Divide | True | 1.252x | 1 | 0 |
