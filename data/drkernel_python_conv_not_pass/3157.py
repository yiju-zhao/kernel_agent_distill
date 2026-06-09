import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = self.conv(x)
        x = torch.sigmoid(x)
        x = torch.clamp(x, min=0.0, max=1.0)
        x = x + self.bias
        return x


batch_size = 128
in_channels = 3
out_channels = 16
height, width = 32, 32
kernel_size = 3
bias_shape = (out_channels, 1, 1)


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]