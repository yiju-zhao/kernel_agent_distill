import math

import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu


class Model(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, bias_shape: tuple, offset: int = 0):
        super().__init__()
        self.triu = torch.triu
        self.deg2rad = torch.deg2rad
        self.conv2d = torch.nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = torch.nn.Parameter(torch.randn(bias_shape, device='npu'))
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.triu(x, self.offset)
        x = self.deg2rad(x)
        x = self.conv2d(x)
        x = x + self.bias
        return x


def get_inputs():
    batch_size = 16
    in_channels = 3
    out_channels = 64
    kernel_size = (3, 5)
    width = 256
    height = 256
    x = torch.randn(batch_size, in_channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    in_channels = 3
    out_channels = 64
    kernel_size = (3, 5)
    bias_shape = (out_channels, 1, 1)
    return [in_channels, out_channels, kernel_size, bias_shape]