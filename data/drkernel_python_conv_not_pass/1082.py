import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, divisor, channel_size):
        super().__init__()
        self.divisor = divisor
        self.relu = torch.relu
        self.conv = nn.Conv2d(in_channels=3, out_channels=channel_size, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        x = x / self.divisor
        x = self.relu(x)
        return x


batch_size = 16
channel_size = 64
height = 128
width = 128


def get_inputs():
    x = torch.randn(batch_size, 3, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [10, channel_size]