import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {
                "conv1": nn.Conv2d(in_channels, out_channels, kernel_size),
                "conv2": nn.Conv2d(out_channels, out_channels, kernel_size),
            }
        )

    def forward(self, x):
        x = self.module_dict["conv1"](x)
        x = torch.rsqrt(torch.relu(x) + 1e-5)
        x = self.module_dict["conv2"](x)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
height, width = 32, 32
kernel_size = 3


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]