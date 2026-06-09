import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, padding):
        super().__init__()
        self.silu = nn.SiLU()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = self.silu(x)
        x = F.conv1d(x, self.conv.weight, self.conv.bias + self.bias, padding=self.conv.padding)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 3
padding = 1
bias_shape = (out_channels,)


def get_inputs():
    x = torch.randn(batch_size, in_channels, 256, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape, padding]