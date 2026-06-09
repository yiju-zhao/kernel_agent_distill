import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.conv3d = nn.Conv3d(in_channels, mid_channels, kernel_size, stride=stride, padding=padding)
        self.conv3d_1 = nn.Conv3d(mid_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = self.silu(x)
        x = self.conv3d(x)
        x = self.silu(x)
        x = self.conv3d_1(x)
        x = x + self.bias
        return x


batch_size = 16
in_channels = 3
mid_channels = 64
out_channels = 256
depth, height, width = 5, 32, 32
kernel_size = (3, 3, 3)
stride = 1
padding = (1, 1, 1)
bias_shape = (out_channels, 1, 1, 1)


def get_inputs():
    return [torch.randn(batch_size, in_channels, depth, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, mid_channels, out_channels, kernel_size, stride, padding, bias_shape]