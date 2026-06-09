import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, pad_size):
        super().__init__()
        self.seq = nn.Sequential(
            nn.ZeroPad2d(padding=pad_size), nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        )

    def forward(self, x):
        return self.seq(x)


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 3
padding = 1
pad_size = (2, 2, 2, 2)
width = 256
height = 256


def get_inputs():
    x = torch.randn(batch_size, in_channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, padding, pad_size]