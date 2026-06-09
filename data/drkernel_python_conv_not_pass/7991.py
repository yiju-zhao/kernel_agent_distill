import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, upsampling_scale):
        super().__init__()
        self.upsample = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.interpolate = upsampling_scale

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.interpolate)
        x = self.upsample(x)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
length = 32
kernel_size = 3
stride = 2
padding = 1
upsampling_scale = 2.0


def get_inputs():
    return [torch.randn(batch_size, in_channels, length, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, upsampling_scale]