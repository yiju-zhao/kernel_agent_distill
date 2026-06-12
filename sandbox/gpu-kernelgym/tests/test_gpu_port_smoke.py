import os, subprocess, sys
CLONE = os.environ["CLONE"]
def test_no_torch_npu_refs_remain():
    out = subprocess.run(
        ["grep","-rnE", r"torch_npu|torch\.npu|ProfilerActivity\.NPU|ASCEND_RT_VISIBLE_DEVICES|npu:[0-9]|\.npu\(",
         os.path.join(CLONE,"kernelgym/toolkit/kernelbench")],
        capture_output=True, text=True)
    assert out.stdout.strip()=="", f"NPU refs remain:\n{out.stdout}"
def test_toolkit_imports_under_cuda():
    env=dict(os.environ, PYTHONPATH=CLONE)
    r=subprocess.run([sys.executable,"-c",
        "from kernelgym.toolkit.kernelbench import correctness, profiling, timing, pipeline, triton_detect, validate_triton_impl; print('ok')"],
        capture_output=True, text=True, env=env)
    assert "ok" in r.stdout, r.stderr
