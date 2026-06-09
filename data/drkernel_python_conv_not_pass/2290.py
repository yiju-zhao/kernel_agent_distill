import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, clamp_min, clamp_max):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, device='npu'))
        self.bias = nn.Parameter(torch.randn(out_channels, device='npu'))

    def forward(self, x):
        x = torch.clamp(x, min=self.clamp_min, max=self.clamp_max)
        x = F.conv1d(x, weight=self.weight, bias=self.bias, stride=self.stride, padding=self.padding)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
length = 32
kernel_size = 3
stride = 2
padding = 1
clamp_min = 0.0
clamp_max = 1.0


def get_inputs():
    return [torch.randn(batch_size, in_channels, length, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, clamp_min, clamp_max]