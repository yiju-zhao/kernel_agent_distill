import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        x = self.conv1d(x)
        x = torch.sum(x, dim=1)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 3
width = 256
stride = 1
padding = 1


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]