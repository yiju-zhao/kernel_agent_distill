"""Device synchronize WITHOUT the aicore watchdog timeout.

`torch.npu.synchronize()` maps to CANN `aclrtSynchronizeDeviceWithTimeout`
(https://www.hiascend.com/document/.../aclcppdevg_03_0057.html) — a device watchdog
that KILLS a slow-but-not-hung kernel with error 507014 ("aicore execution times out").
That false-positives on legitimately slow kernels (e.g. fp32 tl.dot conv), so a
correct-but-slow kernel can't finish even its 5 correctness trials.

This uses the NO-TIMEOUT `aclrtSynchronizeDevice`
(https://www.hiascend.com/document/.../aclcppdevg_03_0056.html) so the call blocks
until the current device is actually idle. The sandbox's per-task wall-clock timeout
(worker task_executor) remains the backstop against a genuinely hung kernel, so
removing the device watchdog does not let a hang lock the box forever.

Falls back to torch.npu.synchronize if libascendcl / the symbol can't be loaded, so
this never breaks the eval on a build where the shim doesn't apply.

NOTE: aclrtSynchronizeDevice syncs the CURRENT ACL device (the one set by
aclrtSetDevice / torch.npu.set_device). The kernelgym workers pin one NPU per
process, so the current device already matches the `device` arg passed below.
"""
import ctypes

import torch

_acl = None
try:  # load once at import; None => fall back to torch's sync
    _acl = ctypes.CDLL("libascendcl.so")
    _acl.aclrtSynchronizeDevice.restype = ctypes.c_int
except Exception:  # noqa: BLE001 - any load/symbol failure -> fallback
    _acl = None


def sync_device(device=None):
    """Block until the current NPU device is idle, with NO watchdog timeout."""
    if _acl is not None:
        ret = _acl.aclrtSynchronizeDevice()  # aclError; 0 == ACL_SUCCESS
        if ret == 0:
            return
        # non-zero: fall through so torch surfaces a meaningful error/state
    torch.npu.synchronize(device=device)
