import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = torch.clamp(x, min=0.0, max=1.0)
        return self.conv1d(x)


batch_size = 64
in_channels = 128
out_channels = 512
kernel_size = 3
stride = 1
padding = 1
bias = True


def get_inputs():
    return [torch.randn(batch_size, in_channels, 1000, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias]