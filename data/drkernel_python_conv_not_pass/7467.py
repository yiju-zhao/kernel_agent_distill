import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, num_features_to_cat):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.num_features_to_cat = num_features_to_cat

    def forward(self, x, additional_features):
        x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, stride=self.conv1d.stride, padding=self.conv1d.padding)
        x = torch.cat((x, additional_features), dim=1)
        return x


batch_size = 128
in_channels = 3
out_channels = 16
length = 128
kernel_size = 5
stride = 1
padding = 2
num_features_to_cat = 8


def get_inputs():
    x = torch.randn(batch_size, in_channels, length, device='npu')
    additional_features = torch.randn(batch_size, num_features_to_cat, length, device='npu')
    return [x, additional_features]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, num_features_to_cat]