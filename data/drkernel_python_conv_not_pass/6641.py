import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.modules_dict = nn.ModuleDict(
            {"conv1": nn.Conv2d(3, 16, kernel_size=3, padding=1), "conv2": nn.Conv2d(16, 32, kernel_size=3, padding=1)}
        )

    def forward(self, x):
        x = self.modules_dict["conv1"](x)
        x = self.modules_dict["conv2"](x)
        x = torch.permute(x, (0, 2, 3, 1))
        return x


batch_size = 128
in_channels = 3
height, width = 32, 32


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    return []