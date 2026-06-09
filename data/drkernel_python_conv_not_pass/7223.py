import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias, divisor):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, bias=bias)
        self.divisor = divisor

    def forward(self, x):
        x = torch.remainder(x, self.divisor)
        x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
height = 32
kernel_size = 3
bias = True
divisor = 3.0


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias, divisor]