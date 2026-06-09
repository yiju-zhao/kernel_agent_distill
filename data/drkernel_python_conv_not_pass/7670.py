import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.conv3d(x)
        x = self.flatten(x)
        return x


batch_size = 16
in_channels = 3
out_channels = 64
depth, height, width = 10, 32, 32
kernel_size = (3, 5, 5)
stride = 1
padding = (1, 2, 2)


def get_inputs():
    return [torch.randn(batch_size, in_channels, depth, height, width, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]


# Note: The bias shape is computed based on the out_channels from the Conv3d operation.
# Since the Conv3d operation has a 3D output, we need to flatten the output to get a 1D tensor for the bias parameter.
bias_shape = (out_channels * depth * height * width,)