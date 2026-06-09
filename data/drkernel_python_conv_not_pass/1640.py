import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.abs = torch.abs
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        x = self.abs(x)
        x = self.conv3d(x)
        return x


batch_size = 1
in_channels = 3
out_channels = 64
kernel_size = (3, 5, 7)  # you can change the kernel size
stride = 1
padding = (1, 2, 3)  # you can change the padding
dilation = (1, 1, 1)  # you can change the dilation


def get_inputs():
    x = torch.randn(batch_size, in_channels, 64, 64, 64, device='npu')  # the size can be changed
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]