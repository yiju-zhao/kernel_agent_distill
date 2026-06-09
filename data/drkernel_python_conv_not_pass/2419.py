import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, device="cpu"):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, device=device))
        self.bias = nn.Parameter(torch.randn(out_channels, device=device))

    def forward(self, x):
        weight = torch.arange(self.weight.numel(), device=self.weight.device, dtype=self.weight.dtype).reshape(
            self.weight.shape
        )
        return F.conv1d(x, weight, self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation)


batch_size = 128
in_channels = 3
out_channels = 16
length = 64
kernel_size = 5
stride = 1
padding = 2
dilation = 1


def get_inputs():
    return [torch.randn(batch_size, in_channels, length, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]