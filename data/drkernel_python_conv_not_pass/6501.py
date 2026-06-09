import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = torch.erf(x)  # Apply torch.erf operation first
        x = self.conv1d(x)  # Followed by nn.Conv1d
        x = x + self.bias
        return x


batch_size = 16
in_channels = 3
out_channels = 64
width = 256
kernel_size = 3
stride = 1
padding = 1
bias_shape = (out_channels, 1)


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]