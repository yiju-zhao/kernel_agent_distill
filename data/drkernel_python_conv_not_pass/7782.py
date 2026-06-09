import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)

    def forward(self, x):
        x = torch.ceil(x)  # Apply torch.ceil to the input tensor
        x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, padding=self.conv1d.padding)  # Apply F.conv1d
        return x


batch_size = 128
in_channels = 16
out_channels = 32
kernel_size = 5
padding = 2


def get_inputs():
    return [torch.randn(batch_size, in_channels, 100, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, padding]