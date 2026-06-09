import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, input_shape, output_shape, kernel_size, stride, padding):
        super().__init__()
        self.conv1 = nn.Conv2d(input_shape[0], 32, kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv2d(32, output_shape, kernel_size, stride=stride, padding=padding)
        self.seq = nn.Sequential(self.conv1, nn.ReLU(), nn.MaxPool2d(2))

    def forward(self, x):
        x = self.seq(x)
        x = torch.squeeze(x)
        return x


batch_size = 16
input_channels = 3
output_channels = 10
height, width = 32, 32
kernel_size = 3
stride = 1
padding = 1


def get_inputs():
    return [torch.randn(batch_size, input_channels, height, width, device='npu')]


def get_init_inputs():
    return [(input_channels, height, width), output_channels, kernel_size, stride, padding]