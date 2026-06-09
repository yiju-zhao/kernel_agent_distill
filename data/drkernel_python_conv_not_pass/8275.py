import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, perm):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))
        self.perm = perm

    def forward(self, x):
        x = torch.transpose(x, self.perm[0], self.perm[1])
        x = F.conv1d(x, self.conv1d.weight, bias=self.bias)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
length = 100
kernel_size = 3
bias_shape = (out_channels,)
perm = (2, 1)


def get_inputs():
    return [torch.randn(batch_size, length, in_channels, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape, perm]