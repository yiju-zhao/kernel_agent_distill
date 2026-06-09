import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, channels, leaky_relu_slope):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1), nn.LeakyReLU(negative_slope=leaky_relu_slope)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.seq(x)


batch_size = 16
channels = 32
leaky_relu_slope = 0.01
width = 128
height = 128


def get_inputs():
    x = torch.randn(batch_size, channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [channels, leaky_relu_slope]