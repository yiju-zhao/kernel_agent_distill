import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels_transpose,
        out_channels_conv,
        kernel_size_transpose,
        kernel_size_conv,
        stride,
        padding,
        bias_shape,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels, out_channels_transpose, kernel_size_transpose, stride=stride, padding=padding
        )
        self.conv = nn.Conv1d(out_channels_transpose, out_channels_conv, kernel_size_conv, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape, device='npu'))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.conv(x)
        x = x + self.bias
        return x


batch_size = 64
in_channels = 128
out_channels_transpose = 256
out_channels_conv = 1024
kernel_size_transpose = 3
kernel_size_conv = 5
stride = 1
padding = 3
bias_shape = (out_channels_conv, 1)


def get_inputs():
    return [torch.randn(batch_size, in_channels, 768, device='npu')]


def get_init_inputs():
    return [
        in_channels,
        out_channels_transpose,
        out_channels_conv,
        kernel_size_transpose,
        kernel_size_conv,
        stride,
        padding,
        bias_shape,
    ]