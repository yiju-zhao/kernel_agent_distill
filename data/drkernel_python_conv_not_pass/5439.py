import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, negative_slope: float):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.leaky_relu(x)
        x = self.conv1d(x)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 5
width = 256
height = 1
negative_slope = 0.01


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, negative_slope]