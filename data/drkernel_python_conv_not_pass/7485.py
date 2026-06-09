import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, pad_width):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.pad_width = pad_width
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, device='npu'))
        self.bias = nn.Parameter(torch.randn(out_channels, device='npu'))

    def forward(self, x):
        x = F.pad(x, (self.pad_width, self.pad_width))
        x = F.conv1d(x, self.weight, self.bias, self.stride, 0, self.dilation)
        return x


batch_size = 32
in_channels = 8
out_channels = 16
length = 128
kernel_size = 5
stride = 1
padding = 0
dilation = 1
pad_width = 2


def get_inputs():
    return [torch.randn(batch_size, in_channels, length, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, pad_width]