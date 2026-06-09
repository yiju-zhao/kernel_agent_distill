import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        x = self.conv(x)
        x = F.relu(x)  # Applying ReLU from torch.nn.functional
        x = F.sigmoid(x)  # Applying Sigmoid from torch.nn.functional
        return x


batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5)
stride = 1
padding = (1, 2)
height, width = 256, 256  # Assuming the input tensor size is (batch_size, in_channels, height, width)


def get_inputs():
    # Return a batch of random inputs with the specified shape
    return [torch.randn(batch_size, in_channels, height, width, device='npu')]


def get_init_inputs():
    # Return the parameters needed to initialize the model
    return [in_channels, out_channels, kernel_size, stride, padding]