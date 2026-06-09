import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias, dim, index):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.dim = dim
        self.index = nn.Parameter(index, requires_grad=False)

    def forward(self, x):
        x = self.conv3d(x)
        x = torch.index_select(x, self.dim, self.index)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
depth, height, width = 16, 32, 32
kernel_size = 3
bias = True
dim = 1
index = torch.tensor([0, 1, 3, 5, 7], dtype=torch.long)


def get_inputs():
    x = torch.randn(batch_size, in_channels, depth, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias, dim, index]