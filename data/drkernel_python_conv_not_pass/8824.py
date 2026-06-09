import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, target_size):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.target = nn.Parameter(torch.randn(target_size, device='npu'))

    def forward(self, x):
        x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, padding=self.conv1d.padding)
        loss = F.mse_loss(x, self.target)
        return loss


batch_size = 128
in_channels = 3
out_channels = 16
seq_length = 64
kernel_size = 3
padding = 1
target_size = (batch_size, out_channels, seq_length)


def get_inputs():
    return [torch.randn(batch_size, in_channels, seq_length, device='npu')]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, padding, target_size]