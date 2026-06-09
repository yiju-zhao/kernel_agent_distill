import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, prelu_num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=prelu_num_parameters)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.prelu(x)
        x = self.conv(x)
        return x


batch_size = 64
in_channels = 3
out_channels = 64
height, width = 224, 224
kernel_size = 3
prelu_num_parameters = 1


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, prelu_num_parameters]