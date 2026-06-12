import os, sys
sys.path.insert(0, os.environ["CLONE"])
from kernelgym.toolkit.kernelbench.validate_triton_impl import fillKernelExecResult

class R:
    def __init__(self): self.decoy_kernel=False; self.metadata={}

PURE = '''
import torch, triton, triton.language as tl
@triton.jit
def k(x_ptr,y_ptr,n,BLOCK:tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK); m=offs<n
    tl.store(y_ptr+offs, tl.load(x_ptr+offs,mask=m)*2.0, mask=m)
class ModelNew(torch.nn.Module):
    def forward(self,x):
        y=torch.empty_like(x); n=x.numel(); k[(triton.cdiv(n,1024),)](x,y,n,1024); return y
'''
HYBRID = '''
import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def k(x_ptr,y_ptr,n,BLOCK:tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK); m=offs<n
    tl.store(y_ptr+offs, tl.load(x_ptr+offs,mask=m), mask=m)
class ModelNew(nn.Module):
    def __init__(self): super().__init__(); self.conv=nn.Conv2d(3,3,3)
    def forward(self,x): return self.conv(x)
'''
STUB = '''
import torch, torch.nn as nn
class ModelNew(nn.Module):
    def forward(self,x): return x*2
'''

def _flagged(src):
    r=R(); fillKernelExecResult(r, src); return r.decoy_kernel

def test_pure_triton_passes():   assert _flagged(PURE)   is False
def test_hybrid_flagged():       assert _flagged(HYBRID) is True
def test_stub_flagged():         assert _flagged(STUB)   is True
