import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_features: int, out_features: int, in_channels: int, out_channels: int, kernel_size: tuple):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = torch.mm(x, self.linear.weight.T) + self.linear.bias
        y = self.conv2d(y)
        return x, y


batch_size = 128
in_features = 512
out_features = 1024
in_channels = 3
out_channels = 64
height = 32
width = 32
kernel_size = (3, 3)


def get_inputs():
    x = torch.randn(batch_size, in_features, device='npu')
    y = torch.randn(batch_size, in_channels, height, width, device='npu')
    return [x, y]


def get_init_inputs():
    return [in_features, out_features, in_channels, out_channels, kernel_size]