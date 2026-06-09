import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = F.conv1d(
            x,
            self.conv1d.weight,
            self.conv1d.bias,
            self.conv1d.stride,
            self.conv1d.padding,
            self.conv1d.dilation,
            self.conv1d.groups,
        )
        x = x + self.bias
        x = torch.log_softmax(x, dim=1)
        return x


batch_size = 32
in_channels = 64
out_channels = 32
width = 256
kernel_size = 3
bias_shape = (out_channels, 1)


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]