import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple,
        stride: tuple = (1, 1, 1),
        padding: tuple = (0, 0, 0),
        dilation: tuple = (1, 1, 1),
        bias: bool = False,
    ):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv3d(x)
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = torch.matmul(x, x.t())  # Matrix multiplication
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5, 7)
depth = 64
width = 256
height = 256
stride = (2, 2, 2)
padding = (1, 2, 3)
dilation = (2, 1, 1)


def get_inputs():
    x = torch.randn(batch_size, in_channels, depth, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]