import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
from torch import nn


class Model(nn.Module):
    def __init__(self, layers, params_list):
        super(Model, self).__init__()
        self.seq = nn.Sequential(*layers)
        self.params = nn.ParameterList(params_list)

    def forward(self, x):
        x = self.seq(x)
        return x


def get_inputs():
    # Define the input tensor shape, e.g., [batch_size, channels, height, width]
    input_shape = (16, 3, 64, 64)
    return [torch.randn(*input_shape, device='npu')]


def get_init_inputs():
    # Define the layers and parameters for the nn.Sequential and nn.ParameterList
    # For simplicity, let's create a model with one Conv2d layer
    layer = nn.Conv2d(3, 16, kernel_size=3, padding=1)
    param = nn.Parameter(torch.randn(16, device='npu'))
    layers = [layer]
    params = [param]
    return layers, params