import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, upscale_factor, input_channels):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.conv = nn.Conv2d(input_channels, input_channels * upscale_factor**2, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        x = nn.PixelShuffle(self.upscale_factor)(x)
        x = torch.nansum(x, dim=1, keepdim=True)  # Sum over all other dimensions
        return x


batch_size = 16
input_channels = 3
width = 64
height = 64
upscale_factor = 2


def get_inputs():
    return [torch.randn(batch_size, input_channels, height, width, device='npu')]


def get_init_inputs():
    return [upscale_factor, input_channels]