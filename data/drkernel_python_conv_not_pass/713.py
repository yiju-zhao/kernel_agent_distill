import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = self.conv1d(x)
        x = torch.selu(x)
        return x


batch_size = 32
in_channels = 16
out_channels = 32
kernel_size = 5
stride = 1
padding = 2


def get_inputs():
    return [torch.randn(batch_size, in_channels, 100, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, True]