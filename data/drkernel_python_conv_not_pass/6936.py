import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, conv_params, conv3d_params):
        super().__init__()
        self.module_dict = nn.ModuleDict({"conv": nn.Conv2d(**conv_params), "conv3d": nn.Conv3d(**conv3d_params)})

    def forward(self, x):
        x = self.module_dict["conv3d"](x)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5)
width = 256
height = 256
depth = 32
stride = 1
padding = (1, 2)
dilation = (2, 1)


def get_inputs():
    x = torch.randn(batch_size, in_channels, depth, height, width, device='npu')
    return [x]


def get_init_inputs():
    conv_params = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "kernel_size": kernel_size,
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "bias": False,
    }
    conv3d_params = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "kernel_size": kernel_size + (1,),
        "stride": stride,
        "padding": padding + (0,),
        "dilation": dilation + (1,),
        "bias": False,
    }
    return [conv_params, conv3d_params]