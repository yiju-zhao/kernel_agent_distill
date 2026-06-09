import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super(Model, self).__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        out = self.conv3d(x)
        out = torch.cos(out)
        return out


def get_inputs():
    return [torch.randn(1, 1, 16, 32, 32, device='npu')]


def get_init_inputs():
    return [1, 1, (3, 3, 3), 1, (1, 1, 1)]