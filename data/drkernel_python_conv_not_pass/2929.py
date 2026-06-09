import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, bias=bias)

    def forward(self, x):
        x = torch.log(x + 1e-6)  # Adding a small constant to avoid log(0)
        x = F.conv1d(
            x,
            self.conv1d.weight,
            bias=self.conv1d.bias,
            stride=self.conv1d.stride,
            padding=self.conv1d.padding,
            dilation=self.conv1d.dilation,
            groups=self.conv1d.groups,
        )
        return x


batch_size = 128
in_channels = 3
out_channels = 16
length = 64
kernel_size = 3
bias = True


def get_inputs():
    x = torch.rand(batch_size, in_channels, length)  # Using rand to ensure all values are positive for log
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias]