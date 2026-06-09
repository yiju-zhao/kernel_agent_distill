import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        x = torch.median(x, dim=-1).values
        x = self.conv1d(x.unsqueeze(1))
        return x


batch_size = 128
in_channels = 1
out_channels = 16
kernel_size = 3
stride = 1
padding = 1
dilation = 1
bias = False
seq_length = 32


def get_inputs():
    return [torch.randn(batch_size, in_channels, seq_length, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias]