import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bool(bias_shape),
        )
        if bias_shape is not None:
            self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = self.conv(x)
        if hasattr(self, "bias"):
            x = torch.multiply(x, self.bias)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5)
width = 256
height = 256
stride = 1
padding = (1, 2)
dilation = (2, 1)
bias_shape = (out_channels, 1, 1)


def get_inputs():
    x = torch.randn(batch_size, in_channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias_shape]