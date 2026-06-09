import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(
        self,
        in_channels_1d: int,
        out_channels_1d: int,
        kernel_size_1d: int,
        in_channels_3d: int,
        out_channels_3d: int,
        kernel_size_3d: tuple,
    ):
        super().__init__()
        self.weight_1d = nn.Parameter(torch.randn(out_channels_1d, in_channels_1d, kernel_size_1d, device='npu'))
        self.conv3d = nn.Conv3d(in_channels_3d, out_channels_3d, kernel_size_3d)

    def forward(self, x1d: torch.Tensor, x3d: torch.Tensor) -> torch.Tensor:
        x1d = F.conv1d(x1d, self.weight_1d)
        x3d = self.conv3d(x3d)
        return x1d, x3d


batch_size = 32
in_channels_1d = 8
out_channels_1d = 16
kernel_size_1d = 3
width_1d = 128
in_channels_3d = 3
out_channels_3d = 16
kernel_size_3d = (3, 3, 3)
depth = 32
height = 32
width_3d = 32


def get_inputs():
    x1d = torch.randn(batch_size, in_channels_1d, width_1d, device='npu')
    x3d = torch.randn(batch_size, in_channels_3d, depth, height, width_3d, device='npu')
    return [x1d, x3d]


def get_init_inputs():
    return [in_channels_1d, out_channels_1d, kernel_size_1d, in_channels_3d, out_channels_3d, kernel_size_3d]