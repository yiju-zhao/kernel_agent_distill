import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape, leaky_relu_negative_slope):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.leaky_relu = nn.LeakyReLU(negative_slope=leaky_relu_negative_slope)
        self.zero_pad = nn.ZeroPad2d(padding)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = self.conv(x)
        x = self.leaky_relu(x)
        x = self.zero_pad(x)
        x = x + self.bias
        return x


batch_size = 128
in_channels = 3
out_channels = 16
height, width = 32, 32
kernel_size = 3
stride = 1
padding = 1
bias_shape = (out_channels, 1, 1)
leaky_relu_negative_slope = 0.01


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape, leaky_relu_negative_slope]