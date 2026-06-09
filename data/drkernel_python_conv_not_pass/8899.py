import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super(Model, self).__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        x = self.conv1d(x)
        x = torch.prod(x, dim=1, keepdim=True)  # Compute product along the channel dimension
        return x


batch_size = 64
in_channels = 16
out_channels = 8
kernel_size = 3
stride = 1
padding = 1
dilation = 1
bias = False


def get_inputs():
    x = torch.randn(batch_size, in_channels, 200, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation, bias]