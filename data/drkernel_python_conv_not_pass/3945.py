import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, input_size, pad_size, num_classes):
        super().__init__()
        self.padding = pad_size
        self.conv = nn.Conv2d(input_size, num_classes, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.pad(x, self.padding)
        x = F.softplus(x)
        x = self.conv(x)
        return x


batch_size = 16
input_size = 3
num_classes = 64
height = 256
width = 256
pad_size = (1, 1, 1, 1)


def get_inputs():
    x = torch.randn(batch_size, input_size, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [input_size, pad_size, num_classes]