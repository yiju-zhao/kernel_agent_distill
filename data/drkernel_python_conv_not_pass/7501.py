import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, bias_shape: tuple):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.conv1d(
            x,
            self.conv1d.weight,
            self.conv1d.bias,
            self.conv1d.stride,
            self.conv1d.padding,
            self.conv1d.dilation,
            self.conv1d.groups,
        )
        x = F.relu(x)
        x = x + self.bias
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (5,)
width = 256
height = 1
stride = 1
padding = 0
dilation = 1
groups = 1
bias_shape = (out_channels, 1)


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]