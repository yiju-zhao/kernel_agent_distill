import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, fill_value):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.fill_value = fill_value

    def forward(self, x, mask):
        x = self.conv2d(x)
        x = torch.masked_fill(x, mask, self.fill_value)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
height, width = 32, 32
kernel_size = 3
stride = 2
padding = 1
fill_value = 0.0


def get_inputs():
    x = torch.randn(batch_size, in_channels, height, width, device='npu')
    mask = torch.randint(0, 2, (batch_size, out_channels, height // stride, width // stride)).bool()
    return [x, mask]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, fill_value]