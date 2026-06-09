import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.sequential = nn.Sequential(*layers)

    def forward(self, x):
        x = self.sequential(x)
        return torch.round(x)


def get_inputs():
    in_channels = 3
    height, width = 256, 256
    x = torch.randn(16, in_channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    in_channels = 3
    out_channels = 16
    kernel_size = (3, 5)
    stride = 1
    padding = (1, 2)
    dilation = (2, 1)
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation),
        nn.ReLU(),
    ]
    return [layers]