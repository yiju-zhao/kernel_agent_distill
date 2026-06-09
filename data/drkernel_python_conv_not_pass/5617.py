import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode=mode)
        self.module_dict = nn.ModuleDict(
            {"conv1": nn.Conv2d(1, 8, kernel_size=3, padding=1), "conv2": nn.Conv2d(8, 1, kernel_size=3, padding=1)}
        )

    def forward(self, x):
        x = self.upsample(x)
        # Use ModuleDict to apply two convolutions
        x = self.module_dict["conv1"](x)
        x = self.module_dict["conv2"](x)
        return x


batch_size = 128
height, width = 32, 32
scale_factor = (2, 2)
mode = "bilinear"  # Other modes such as 'nearest', 'bicubic', etc. can also be used


def get_inputs():
    return [torch.randn(batch_size, 1, height, width, device='npu')]


def get_init_inputs():
    return [scale_factor, mode]