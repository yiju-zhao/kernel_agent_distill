import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, kernel_size, in_channels, out_channels, stride, padding):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        x = torch.log(
            1 + torch.exp(x)
        )  # torch.exp(x) is equivalent to e^x, which is a different way to compute torch.relu(x)
        return self.conv1d(x)


batch_size = 16
in_channels = 64
out_channels = 32
kernel_size = 5
width = 256  # this is the length of the 1D signal
stride = 1
padding = 2


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [kernel_size, in_channels, out_channels, stride, padding]