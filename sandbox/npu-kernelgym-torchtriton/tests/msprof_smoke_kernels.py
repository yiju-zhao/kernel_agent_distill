"""Known-correct (reference, kernel) pairs for the msprof integration smoke test.

Each entry is a self-contained DR.Kernel / KernelBench task:
  - `entry_point`     : the reference class name ("Model"); the kernel class is
                        `<entry_point>New` ("ModelNew"), matching the server's
                        `/evaluate` contract.
  - `reference_code`  : defines `Model`, `get_inputs()`, `get_init_inputs()`.
  - `kernel_code`     : defines a `@triton.jit` kernel + `ModelNew` that calls it.

These are deliberately simple, elementwise kernels that are known to compile and
pass correctness on Triton-Ascend (add + identity are taken from shapes that
already passed in production eval logs; relu uses `tl.maximum`, the elementwise
max — NOT `tl.max`, which is a reduction and fails to compile here). The point is
to exercise the msprof path end-to-end without waiting for the RL agent to emit a
correct kernel, so every entry MUST stay correct.

Shared by:
  - tests/test_msprof_integration.py            (KernelGYM, in-process)
  - recipe/drkernel/tests/test_msprof_integration_trainer.py  (trainer HTTP path)
"""

from __future__ import annotations

# Each kernel's @triton.jit function name — handy for asserting that
# `msprof op --kernel-name=<name>` actually targeted the custom kernel.
CORRECT_KERNELS = [
    {
        "name": "elementwise_add",
        "entry_point": "Model",
        "triton_kernel_name": "add_kernel",
        "reference_code": '''
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return x + y

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(4096, device='npu'), torch.randn(4096, device='npu')]
''',
        "kernel_code": '''
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)

class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        output = torch.empty_like(x)
        n_elements = x.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
        return output

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(4096, device='npu'), torch.randn(4096, device='npu')]
''',
    },
    {
        "name": "relu",
        "entry_point": "Model",
        "triton_kernel_name": "relu_kernel",
        "reference_code": '''
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.relu(x)

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(4096, device='npu')]
''',
        "kernel_code": '''
import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # tl.maximum is the ELEMENTWISE max; tl.max is a reduction (won't compile here)
    out = tl.maximum(x, 0.0)
    tl.store(output_ptr + offsets, out, mask=mask)

class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        output = torch.empty_like(x)
        n_elements = x.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        relu_kernel[grid](x, output, n_elements, BLOCK_SIZE=1024)
        return output

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(4096, device='npu')]
''',
    },
    {
        "name": "identity",
        "entry_point": "Model",
        "triton_kernel_name": "identity_kernel",
        "reference_code": '''
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.clone()

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(4096, device='npu')]
''',
        "kernel_code": '''
import torch
import triton
import triton.language as tl

@triton.jit
def identity_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x, mask=mask)

class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        output = torch.empty_like(x)
        n_elements = x.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
        identity_kernel[grid](x, output, n_elements, BLOCK_SIZE=1024)
        return output

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(4096, device='npu')]
''',
    },
]
