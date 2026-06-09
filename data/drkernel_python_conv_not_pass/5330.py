import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.id = nn.Identity()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)

    def forward(self, x):
        x = self.id(x)
        x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, self.conv1d.stride, self.conv1d.padding)
        return x


batch_size = 16
in_channels = 64
out_channels = 128
height = 256
width = 1024
kernel_size = 3
padding = 1


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, padding]