import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        x = F.conv1d(
            x, self.conv1d.weight, self.conv1d.bias, stride=self.stride, padding=self.padding, dilation=self.dilation
        )
        x = nn.GLU()(x)
        return x


batch_size = 128
in_channels = 32
out_channels = 64
length = 128
kernel_size = 5
stride = 1
padding = 2
dilation = 1
bias = True


def get_inputs():
    return [torch.randn(batch_size, in_channels, length, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias]