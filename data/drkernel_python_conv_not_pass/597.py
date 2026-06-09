import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, vec_dim):
        super().__init__()
        self.vector_sum = nn.Conv2d(vec_dim, 1, kernel_size=1, bias=False)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.vector_sum(x)
        x = self.gelu(x)
        return x


def get_inputs():
    vec_dim = 64
    batch_size = 32
    height, width = 64, 64
    x = torch.randn(batch_size, vec_dim, height, width, device='npu')
    return [x]


def get_init_inputs():
    return [64]