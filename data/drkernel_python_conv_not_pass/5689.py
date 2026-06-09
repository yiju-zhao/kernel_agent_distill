import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, module_dict):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        x = self.conv_transpose(x)
        for name, module in self.module_dict.items():
            x = module(x)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
height, width = 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1

module_dict = {
    "conv1": nn.Conv2d(out_channels, out_channels * 2, kernel_size=3, padding=1),
    "relu": nn.ReLU(),
    "conv2": nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1),
}


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, module_dict]