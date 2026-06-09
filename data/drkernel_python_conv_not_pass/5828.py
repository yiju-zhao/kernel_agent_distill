import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias_shape):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=True
        )
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = self.conv3d(x)
        x = self.leaky_relu(x)
        x = x + self.bias
        return x


batch_size = 2
in_channels = 3
out_channels = 64
depth, height, width = 16, 32, 32
kernel_size = (3, 5, 5)
stride = (1, 2, 2)
padding = (1, 2, 2)
dilation = (1, 1, 1)
bias_shape = (out_channels, 1, 1, 1)


def get_inputs():
    return [torch.randn(batch_size, in_channels, depth, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias_shape]