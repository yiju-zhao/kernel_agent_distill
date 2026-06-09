import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding_value):
        super().__init__()
        self.seq = nn.Sequential(
            nn.ConstantPad1d(kernel_size, padding_value), nn.Conv1d(in_channels, out_channels, kernel_size)
        )

    def forward(self, x):
        return self.seq(x)


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5)
width = 256


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size[1], 0.0]