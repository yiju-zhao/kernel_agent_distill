import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, interpolate_scale_factor, interpolate_mode, module_dict_keys, module_dict_values):
        super().__init__()
        self.interpolate_scale_factor = interpolate_scale_factor
        self.interpolate_mode = interpolate_mode
        self.module_dict = nn.ModuleDict(dict(zip(module_dict_keys, module_dict_values)))

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.interpolate_scale_factor, mode=self.interpolate_mode)
        for key in self.module_dict.keys():
            x = self.module_dict[key](x)
        return x


batch_size = 16
height, width = 256, 256
interpolate_scale_factor = (0.5, 0.5)
interpolate_mode = "bilinear"
module_dict_keys = ["conv1", "conv2"]
conv1_in_channels, conv1_out_channels = 3, 64
conv1_kernel_size = (3, 5)
conv2_in_channels, conv2_out_channels = conv1_out_channels, 128
conv2_kernel_size = (3, 5)


def get_inputs():
    return [torch.randn(batch_size, 3, height, width, device='npu')]


def get_init_inputs():
    conv1 = nn.Conv2d(conv1_in_channels, conv1_out_channels, conv1_kernel_size)
    conv2 = nn.Conv2d(conv2_in_channels, conv2_out_channels, conv2_kernel_size)
    return [interpolate_scale_factor, interpolate_mode, module_dict_keys, [conv1, conv2]]