import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias_shape is not None
        )
        if bias_shape is not None:
            self.bias = nn.Parameter(torch.randn(*bias_shape, device='npu'))

    def forward(self, x):
        x_clone = torch.clone(x)  # torch.clone is used here
        x = self.conv3d(x)
        if hasattr(self, "bias"):
            x = x + self.bias
        return x_clone, x


batch_size = 1
in_channels = 1
out_channels = 2
depth, height, width = 3, 4, 5
kernel_size = (3, 3, 3)
stride = (1, 2, 2)
padding = (1, 1, 1)
bias_shape = (out_channels, 1, 1, 1)


def get_inputs():
    x = torch.randn(batch_size, in_channels, depth, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]