import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, min_clamp_value, layers):
        super().__init__()
        self.layers = nn.ModuleDict(layers)
        self.clamp_min_value = min_clamp_value

    def forward(self, x):
        for layer in self.layers.values():
            x = layer(x)
        x = torch.clamp_min(x, self.clamp_min_value)
        return x


def get_inputs():
    return [torch.randn(16, 3, 256, 256, device='npu')]


def get_init_inputs():
    # Define a dictionary of layers for the ModuleDict
    layers = {
        "conv1": nn.Conv2d(3, 64, kernel_size=3, padding=1),
        "relu1": nn.ReLU(),
        "conv2": nn.Conv2d(64, 128, kernel_size=3, padding=1),
        "relu2": nn.ReLU(),
    }
    return [0.1, layers]  # Clamp min value and the dictionary of layers