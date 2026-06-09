import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.conv1d = F.conv1d
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, device='npu'))
        self.bias = nn.Parameter(torch.randn(out_channels, device='npu'))

    def forward(self, x):
        x = torch.log2(x)
        x = self.conv1d(
            x, weight=self.weight, bias=self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation
        )
        return x


batch_size = 128
in_channels = 8
out_channels = 16
length = 64
kernel_size = 5
stride = 2
padding = 2
dilation = 1


def get_inputs():
    x = torch.rand(batch_size, in_channels, length) + 1e-6  # Ensure no zero values for log2
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]