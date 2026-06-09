import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, device='npu')),
                "bias": nn.Parameter(torch.randn(bias_shape, device='npu')),
            }
        )

    def forward(self, x):
        weight = self.params["weight"]
        bias = self.params["bias"]
        x = F.conv1d(x, weight, bias=bias)
        return x


batch_size = 128
in_channels = 64
out_channels = 32
kernel_size = 3
bias_shape = (out_channels,)


def get_inputs():
    return [torch.randn(batch_size, in_channels, 100, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]