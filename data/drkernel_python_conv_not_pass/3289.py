import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        x = torch.sqrt(x)
        x = self.conv1d(x)
        return x


batch_size = 64
in_channels = 128
out_channels = 256
length = 1024
kernel_size = 3
stride = 1
padding = 1
dilation = 1
bias = True


def get_inputs():
    x = torch.randn(batch_size, in_channels, length, device='npu') ** 2  # Ensure input to sqrt is non-negative
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias]