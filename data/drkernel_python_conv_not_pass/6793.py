import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, channel_in, channel_out, padding_size, constant_value):
        super().__init__()
        self.silu = nn.SiLU()
        self.pad = nn.ConstantPad1d(padding_size, constant_value)
        self.conv = nn.Conv1d(channel_in, channel_out, kernel_size=3)

    def forward(self, x):
        x = self.silu(x)
        x = self.pad(x)
        x = self.conv(x)
        return x


batch_size = 16
channel_in = 64
channel_out = 32
width = 256
padding_size = (3, 2)
constant_value = 0.5


def get_inputs():
    x = torch.randn(batch_size, channel_in, width, device='npu')
    return [x]


def get_init_inputs():
    return [channel_in, channel_out, padding_size, constant_value]