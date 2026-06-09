import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape, shifts):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))
        self.shifts = shifts

    def forward(self, x):
        x = torch.roll(x, shifts=self.shifts, dims=[2])
        x = F.conv1d(
            x, self.conv.weight, self.conv.bias + self.bias, stride=self.conv.stride, padding=self.conv.padding
        )
        return x


batch_size = 128
in_channels = 3
out_channels = 16
width = 32
kernel_size = 3
stride = 1
padding = 1
bias_shape = (out_channels,)
shifts = (1,)


def get_inputs():
    return [torch.randn(batch_size, in_channels, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape, shifts]