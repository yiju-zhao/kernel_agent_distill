# NPU Conv10 Problem List

This is the default first-10 set used by `distill/geak/run_npu_conv10_xhigh.sh` with `distill/problems/problems_npu_conv.jsonl`.

| # | idx | name | source | key sizes / params | reference ops |
|---:|---:|---|---|---|---|
| 1 | 0 | `1082` | `data/drkernel_python_conv_not_pass/1082.py` | batch_size=16<br>channel_size=64<br>height=128<br>width=128 | self.conv = nn.Conv2d<br>self.relu |
| 2 | 1 | `1093` | `data/drkernel_python_conv_not_pass/1093.py` | batch_size=16<br>in_channels=3<br>out_channels=64<br>height=224<br>width=224<br>kernel_size=5<br>stride=1<br>padding=2<br>dilation=1<br>bias=False | self.conv = nn.Conv2d<br>self.tanh<br>self.avgpool |
| 3 | 2 | `1108` | `data/drkernel_python_conv_not_pass/1108.py` | batch_size=32<br>in_channels=64<br>out_channels=128<br>kernel_size=3<br>stride=1<br>padding=1 | self.conv = nn.Conv2d<br>torch.abs |
| 4 | 3 | `1203` | `data/drkernel_python_conv_not_pass/1203.py` | batch_size=64<br>height=256<br>width=256 | self.conv1 = nn.Conv2d<br>self.conv2 = nn.Conv2d<br>torch.relu |
| 5 | 4 | `1360` | `data/drkernel_python_conv_not_pass/1360.py` | batch_size=16<br>in_channels=1<br>out_channels=64<br>width=256<br>kernel_size=3 | self.conv1d = nn.Conv1d |
| 6 | 5 | `1420` | `data/drkernel_python_conv_not_pass/1420.py` | - | self.module_dict.values |
| 7 | 6 | `1532` | `data/drkernel_python_conv_not_pass/1532.py` | batch_size=32<br>kernel_size=3<br>padding=1 | self.conv1d = nn.Conv1d<br>self.embedding<br>F.conv1d |
| 8 | 7 | `154` | `data/drkernel_python_conv_not_pass/154.py` | batch_size=64<br>in_channels=128<br>out_channels=512<br>kernel_size=3<br>stride=1<br>padding=1<br>bias=True | self.conv1d = nn.Conv1d<br>torch.clamp |
| 9 | 8 | `1640` | `data/drkernel_python_conv_not_pass/1640.py` | batch_size=1<br>in_channels=3<br>out_channels=64<br>kernel_size=(3, 5, 7)<br>stride=1<br>padding=(1, 2, 3)<br>dilation=(1, 1, 1) | self.conv3d = nn.Conv3d<br>self.abs |
| 10 | 9 | `173` | `data/drkernel_python_conv_not_pass/173.py` | batch_size=16<br>in_channels=3<br>out_channels=64<br>width=256<br>kernel_size=3 | self.conv1d = nn.Conv1d<br>torch.relu |

Run defaults: `LIMIT=10`, `GOAL=correct`, `MAX_ROUNDS=3`, `OPUS_EFFORT=xhigh`.
For correctness+speed: `GOAL=fast MAX_ROUNDS=5 OUT_NAME=npu_conv10_xhigh_fast_r5 bash distill/geak/run_npu_conv10_xhigh.sh`.
