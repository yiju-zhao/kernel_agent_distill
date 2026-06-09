import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)

    def forward(self, x):
        x = F.gelu(x)
        x = self.conv(x)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
height = 256
width = 256
kernel_size = (3, 5)
padding = (1, 2)


def get_inputs():
    x = torch.randn(batch_size, in_channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, padding]