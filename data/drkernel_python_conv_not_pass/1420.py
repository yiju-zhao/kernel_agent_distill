import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        for module in self.module_dict.values():
            x = module(x)
        return x


def get_inputs():
    # Define the dimensions for the input tensor
    batch_size = 128
    channels = 3
    height = 224
    width = 224

    # Create a random tensor for input data
    x = torch.randn(batch_size, channels, height, width, device='npu')
    return [x]


def get_init_inputs():
    # Define the modules to be included in the ModuleDict
    module_dict = {
        "conv1": nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
        "relu1": nn.ReLU(),
        "conv2": nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
        "relu2": nn.ReLU(),
    }
    return [module_dict]