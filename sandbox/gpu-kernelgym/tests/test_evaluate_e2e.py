"""End-to-end test: start GPU-newstd server on :10908 and verify decoy_kernel gate."""
import json
import urllib.request
import uuid

URL = "http://127.0.0.1:10908"


def _post(path, payload):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def test_health():
    with urllib.request.urlopen(URL + "/health", timeout=10) as r:
        assert r.status == 200, f"Health check failed: status {r.status}"


def test_evaluate_hybrid_is_decoy():
    """A torch-hybrid kernel (uses nn.Conv2d in forward instead of a Triton kernel)
    must be flagged as decoy_kernel=True by the new AST gate."""
    ref = (
        "import torch, torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self): super().__init__(); self.c=nn.Conv2d(3,3,3)\n"
        "    def forward(self,x): return self.c(x)\n"
        "def get_init_inputs(): return []\n"
        "def get_inputs(): return [torch.randn(1,3,16,16)]\n"
    )
    hyb = (
        "import torch, torch.nn as nn\n"
        "class ModelNew(nn.Module):\n"
        "    def __init__(self): super().__init__(); self.c=nn.Conv2d(3,3,3)\n"
        "    def forward(self,x): return self.c(x)\n"
        "def get_init_inputs(): return []\n"
        "def get_inputs(): return [torch.randn(1,3,16,16)]\n"
    )
    task_id = f"e2e_decoy_test_{uuid.uuid4().hex[:8]}"
    res = _post(
        "/evaluate",
        {
            "task_id": task_id,
            "reference_code": ref,
            "kernel_code": hyb,
            "entry_point": "Model",
            "backend": "triton",
            "reference_backend": "pytorch",
        },
    )
    print("Response:", json.dumps(res, indent=2))
    assert res.get("decoy_kernel") is True, (
        f"Expected decoy_kernel=True, got: {res}"
    )


if __name__ == "__main__":
    test_health()
    print("health: PASSED")
    test_evaluate_hybrid_is_decoy()
    print("evaluate_hybrid_is_decoy: PASSED")
