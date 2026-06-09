import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, upscale_factor, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * upscale_factor**2, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)

    def forward(self, x):
        x = torch.ceil(self.conv(x))  # ceil operation
        x = self.pixel_shuffle(x)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
height, width = 32, 32
upscale_factor = 2


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    return [upscale_factor, in_channels, out_channels]