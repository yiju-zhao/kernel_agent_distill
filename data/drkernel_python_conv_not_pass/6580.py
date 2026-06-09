import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(
        self,
        in_channels_ct,
        out_channels_ct,
        kernel_size_ct,
        stride_ct,
        padding_ct,
        output_padding_ct,
        in_channels_c,
        out_channels_c,
        kernel_size_c,
        stride_c,
        padding_c,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels_ct,
            out_channels_ct,
            kernel_size_ct,
            stride=stride_ct,
            padding=padding_ct,
            output_padding=output_padding_ct,
        )
        self.conv3d = nn.Conv3d(out_channels_ct, out_channels_c, kernel_size_c, stride=stride_c, padding=padding_c)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.unsqueeze(2)  # Add a time dimension to make it 3D
        x = self.conv3d(x)
        return x


batch_size = 16
in_channels_ct = 3
out_channels_ct = 16
height_ct, width_ct = 32, 32
kernel_size_ct = 3
stride_ct = 2
padding_ct = 1
output_padding_ct = 1

out_channels_c = 32
depth_c = 1
kernel_size_c = 3
stride_c = 1
padding_c = 1


def get_inputs():
    return [torch.randn(batch_size, in_channels_ct, height_ct, width_ct, device='npu')]


def get_init_inputs():
    return [
        in_channels_ct,
        out_channels_ct,
        kernel_size_ct,
        stride_ct,
        padding_ct,
        output_padding_ct,
        out_channels_ct,
        out_channels_c,
        kernel_size_c,
        stride_c,
        padding_c,
    ]