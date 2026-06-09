import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(pool_length)
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        x = x + self.bias
        return x


batch_size = 128
input_channels = 3
output_channels = 16
sequence_length = 32
kernel_size = 3
pool_length = 5
bias_shape = (output_channels, 1)


def get_inputs():
    return [torch.randn(batch_size, input_channels, sequence_length, device='npu')]


def get_init_inputs():
    return [input_channels, output_channels, kernel_size, pool_length, bias_shape]