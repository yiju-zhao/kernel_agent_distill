import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = F.conv1d(x, self.conv.weight + self.bias, self.conv.bias, self.conv.stride, self.conv.padding)
        x = torch.reshape(x, (-1, out_channels, 1))
        return x


batch_size = 128
in_channels = 3
out_channels = 16
width = 32
kernel_size = 3
stride = 2
padding = 1
bias_shape = (out_channels, 1, 1)


def get_inputs():
    return [torch.randn(batch_size, in_channels, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]