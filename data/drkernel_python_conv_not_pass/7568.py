import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(
        self,
        in_channels_3d,
        out_channels_3d,
        kernel_size_3d,
        stride_3d,
        padding_3d,
        in_channels_1d,
        out_channels_1d,
        kernel_size_1d,
        stride_1d,
        padding_1d,
        output_padding_1d,
    ):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels_3d, out_channels_3d, kernel_size_3d, stride=stride_3d, padding=padding_3d)
        self.conv_transpose1d = nn.ConvTranspose1d(
            in_channels_1d,
            out_channels_1d,
            kernel_size_1d,
            stride=stride_1d,
            padding=padding_1d,
            output_padding=output_padding_1d,
        )

    def forward(self, x3d, x1d):
        x3d = self.conv3d(x3d)
        x1d = self.conv_transpose1d(x1d)
        return x3d, x1d


batch_size = 32
in_channels_3d = 3
out_channels_3d = 8
depth_3d, height_3d, width_3d = 16, 32, 32
kernel_size_3d = 3
stride_3d = 1
padding_3d = 1
in_channels_1d = 4
out_channels_1d = 12
length_1d = 64
kernel_size_1d = 3
stride_1d = 2
padding_1d = 1
output_padding_1d = 1


def get_inputs():
    x3d = torch.randn(batch_size, in_channels_3d, depth_3d, height_3d, width_3d, device='npu')
    x1d = torch.randn(batch_size, in_channels_1d, length_1d, device='npu')
    return [x3d, x1d]


def get_init_inputs():
    return [
        in_channels_3d,
        out_channels_3d,
        kernel_size_3d,
        stride_3d,
        padding_3d,
        in_channels_1d,
        out_channels_1d,
        kernel_size_1d,
        stride_1d,
        padding_1d,
        output_padding_1d,
    ]