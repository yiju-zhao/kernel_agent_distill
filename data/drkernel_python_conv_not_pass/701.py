import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        bias,
        in_channels2,
        out_channels2,
        kernel_size2,
        stride2,
        padding2,
        dilation2,
        bias2,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.conv2 = nn.Conv2d(
            in_channels2, out_channels2, kernel_size2, stride=stride2, padding=padding2, dilation=dilation2, bias=bias2
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


batch_size = 64
in_channels = 128
out_channels = 64
kernel_size = (3, 3)
stride = 1
padding = (1, 1)
dilation = (1, 1)
bias = True

in_channels2 = 64
out_channels2 = 32
kernel_size2 = (5, 5)
stride2 = 1
padding2 = (2, 2)
dilation2 = (1, 1)
bias2 = False


def get_inputs():
    x = torch.randn(batch_size, in_channels, 128, 128, device='npu')
    return [x]


def get_init_inputs():
    return [
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        bias,
        in_channels2,
        out_channels2,
        kernel_size2,
        stride2,
        padding2,
        dilation2,
        bias2,
    ]