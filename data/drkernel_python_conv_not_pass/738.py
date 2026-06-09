import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.fused_kernel_launch_dilation = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation
        )

    def forward(self, x):
        x = self.fused_kernel_launch_dilation(x)
        x = self.sigmoid(x)
        x = x + F.relu(x)
        return x


batch_size = 32
in_channels = 16
out_channels = 64
kernel_size = (3, 3)
stride = (1, 1)
padding = (1, 1)
dilation = (2, 2)


def get_inputs():
    return [torch.randn(batch_size, in_channels, 64, 64, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]