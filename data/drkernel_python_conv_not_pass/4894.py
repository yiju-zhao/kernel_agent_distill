import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding_mode, pad_width, stride, padding_dilation):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding_dilation)

    def forward(self, x):
        x = F.pad(x, pad=(pad_width, pad_width), mode=padding_mode)
        x = F.conv1d(
            x,
            self.conv1d.weight,
            bias=self.conv1d.bias,
            stride=self.conv1d.stride,
            padding=self.conv1d.padding,
            dilation=self.conv1d.dilation,
        )
        return x


batch_size = 128
in_channels = 32
out_channels = 64
kernel_size = 3
padding_mode = "constant"
pad_width = 1
stride = 1
padding_dilation = 0


def get_inputs():
    return [torch.randn(batch_size, in_channels, 128, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, padding_mode, pad_width, stride, padding_dilation]