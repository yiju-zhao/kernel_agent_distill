import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.relu6 = nn.ReLU6()
        self.conv3d = nn.Conv3d(
            in_channels, mid_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.conv_final = nn.Conv3d(
            mid_channels, out_channels, kernel_size, stride=1, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        x = self.conv3d(x)
        x = self.relu6(x)
        x = self.conv_final(x)
        x = self.relu6(x)
        return x


batch_size = 4
in_channels = 32
mid_channels = 64
out_channels = 64
depth, height, width = 5, 24, 24
kernel_size = 3
stride = 1
padding = 1
dilation = 1
bias = False


def get_inputs():
    return [torch.randn(batch_size, in_channels, depth, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, mid_channels, out_channels, kernel_size, stride, padding, dilation, bias]