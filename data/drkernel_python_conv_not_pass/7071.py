import torch
if not torch.cuda.is_available():
    from torch_npu.contrib import transfer_to_npu
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, modules_cfg, padding_cfg):
        super().__init__()
        self.module_dict = nn.ModuleDict(modules_cfg)
        self.padding = nn.ConstantPad2d(padding_cfg, 0)

    def forward(self, x):
        x = self.padding(x)
        return self.module_dict["mod1"](x)


modules_cfg = {"mod1": nn.Conv2d(1, 16, kernel_size=3)}
padding_cfg = (1, 2, 1, 2)  # pad left/right, pad top/bottom


def get_inputs():
    return [torch.randn(1, 1, 28, 28, device='npu')]


def get_init_inputs():
    return [modules_cfg, padding_cfg]