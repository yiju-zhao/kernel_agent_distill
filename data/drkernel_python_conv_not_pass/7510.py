import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels_list: list, kernel_size: tuple):
        super().__init__()

        # Create a ParameterList to hold the weights and biases
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, device='npu')) for out_channels in out_channels_list]
        )
        self.biases = nn.ParameterList([nn.Parameter(torch.randn(out_channels, device='npu')) for out_channels in out_channels_list])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for weight, bias in zip(self.weights, self.biases):
            # Apply convolution operation
            output = F.conv1d(x, weight, bias=bias)
            outputs.append(output)
        return outputs


batch_size = 1
in_channels = 1
out_channels_list = [16, 32, 64]
kernel_size = 3
width = 256


def get_inputs():
    x = torch.randn(batch_size, in_channels, width, device='npu')
    return [x]


def get_init_inputs():
    return [in_channels, out_channels_list, kernel_size]