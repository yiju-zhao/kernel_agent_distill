import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.avgpool = nn.AvgPool2d(2, stride=2)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.conv(x)
        x = self.avgpool(x)
        x = self.tanh(x)
        return x


in_channels = 3
out_channels = 64
kernel_size = 5
stride = 1
padding = 2
dilation = 1
bias = False
height = 224
width = 224
batch_size = 16


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias]