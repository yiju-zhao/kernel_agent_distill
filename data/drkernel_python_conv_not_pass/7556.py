import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, pad_value, padding_length):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.pad = nn.ConstantPad1d(padding_length, pad_value)

    def forward(self, x):
        x = self.pad(x)
        x = F.conv1d(
            x,
            self.conv.weight,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
        )
        return x


batch_size = 32
in_channels = 8
out_channels = 16
length = 64
kernel_size = 3
stride = 1
padding = 0
dilation = 1
pad_value = 0.0
padding_length = (1, 1)


def get_inputs():
    return [torch.randn(batch_size, in_channels, length, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, pad_value, padding_length]