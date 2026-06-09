import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels1, out_channels2, kernel_size1, kernel_size2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels1, kernel_size=kernel_size1)
        self.conv2 = nn.Conv2d(out_channels1, out_channels2, kernel_size=kernel_size2)

    def forward(self, x):
        x = self.conv1(x)
        x = nn.functional.gelu(x)
        x = self.conv2(x)
        x = nn.functional.gelu(x)
        return x


batch_size = 16
in_channels = 3
out_channels1 = 64
out_channels2 = 32
kernel_size1 = (3, 5)
kernel_size2 = (3, 3)
width = 256
height = 256


def get_inputs():
    x = torch.randn(batch_size, in_channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels1, out_channels2, kernel_size1, kernel_size2]