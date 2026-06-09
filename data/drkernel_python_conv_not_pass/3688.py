import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, kernel_size: int, bias_shape: tuple):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, hidden_channels, kernel_size)
        self.gelu = nn.GELU()
        self.conv2d_out = nn.Conv2d(hidden_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv2d(x)
        x = self.gelu(x)
        x = self.conv2d_out(x)
        x = x + self.bias
        return x


batch_size = 16
in_channels = 3
hidden_channels = 64
out_channels = 128
kernel_size = 3
height = 256
width = 256
bias_shape = (out_channels, 1, 1)


def get_inputs():
    x = torch.randn(batch_size, in_channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, hidden_channels, out_channels, kernel_size, bias_shape]