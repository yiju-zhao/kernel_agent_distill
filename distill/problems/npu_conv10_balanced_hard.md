# NPU Conv10 Balanced Hard Problem List

Balanced 10-problem subset selected from `distill/problems/problems_npu_conv.jsonl` to cover more structural diversity than the default first-10 ordering.

Generated JSONL: `distill/problems/problems_npu_conv10_balanced_hard.jsonl`

| # | idx | name | source | coverage target | key sizes / params |
|---:|---:|---|---|---|---|
| 1 | 3 | `1203` | `data/drkernel_python_conv_not_pass/1203.py` | large two-stage Conv2d + ReLU | batch_size=64<br>height=256<br>width=256 |
| 2 | 64 | `6177` | `data/drkernel_python_conv_not_pass/6177.py` | Sequential Conv2d + ReLU + MaxPool + squeeze | batch_size=16<br>kernel_size=3<br>stride=1<br>padding=1 |
| 3 | 6 | `1532` | `data/drkernel_python_conv_not_pass/1532.py` | Embedding + transpose + functional Conv1d | batch_size=32<br>kernel_size=3<br>padding=1<br>seq_length=512 |
| 4 | 8 | `1640` | `data/drkernel_python_conv_not_pass/1640.py` | large anisotropic Conv3d + abs | batch_size=1<br>in_channels=3<br>out_channels=64<br>kernel_size=(3, 5, 7)<br>stride=1<br>padding=(1, 2, 3)<br>dilation=(1, 1, 1) |
| 5 | 57 | `5689` | `data/drkernel_python_conv_not_pass/5689.py` | ConvTranspose2d + ModuleDict Conv2d chain | batch_size=128<br>in_channels=3<br>out_channels=16<br>kernel_size=3<br>stride=2<br>padding=1 |
| 6 | 106 | `7568` | `data/drkernel_python_conv_not_pass/7568.py` | multi-input/multi-output Conv3d + ConvTranspose1d | batch_size=32 |
| 7 | 96 | `7503` | `data/drkernel_python_conv_not_pass/7503.py` | Conv1d + learned bias + log_softmax | batch_size=32<br>in_channels=64<br>out_channels=32<br>width=256<br>kernel_size=3 |
| 8 | 133 | `8824` | `data/drkernel_python_conv_not_pass/8824.py` | Conv1d + MSE loss scalar reduction | batch_size=128<br>in_channels=3<br>out_channels=16<br>kernel_size=3<br>padding=1<br>seq_length=64 |
| 9 | 135 | `898` | `data/drkernel_python_conv_not_pass/898.py` | two Conv2d + ReLU + slicing/cat | batch_size=16<br>in_channels=6<br>out_channels=8 |
| 10 | 125 | `8397` | `data/drkernel_python_conv_not_pass/8397.py` | AdaptiveAvgPool1d + Conv1d + learned bias | batch_size=128<br>kernel_size=3<br>sequence_length=32<br>pool_length=5 |

Suggested correctness-only run:

```bash
PROBLEMS=$EXP/problems/problems_npu_conv10_balanced_hard.jsonl LIMIT=10 GOAL=correct MAX_ROUNDS=3 OUT_NAME=npu_conv10_balanced_correct_r3 bash distill/geak/run_npu_conv10_xhigh.sh
```

Suggested correctness+speed run:

```bash
PROBLEMS=$EXP/problems/problems_npu_conv10_balanced_hard.jsonl LIMIT=10 GOAL=fast MAX_ROUNDS=5 OUT_NAME=npu_conv10_balanced_fast_r5 bash distill/geak/run_npu_conv10_xhigh.sh
```
