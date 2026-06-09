import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = F.conv1d
        self.ge_threshold = nn.Parameter(torch.randn(1, device='npu'))
        self.conv_with_bias = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True
        )

    def forward(self, x):
        x = self.conv(x, self.conv_with_bias.weight, self.conv_with_bias.bias)
        x = torch.ge(x, self.ge_threshold)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 3
stride = 1
padding = 1
width = 256


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        (out_channels, 1),
    ]  # bias_shape (out_channels, 1) is used for Conv1d