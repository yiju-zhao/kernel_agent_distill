#!/usr/bin/env python3
"""KernelGYM-side msprof integration smoke test (run ON the NPU box).

Feeds known-correct kernels straight into the eval path and checks that msprof
actually produced a summary — no RL agent, no training run required.

Two layers, per kernel:
  A. `profile_and_summarize_source(...)` — the lowest-level `msprof op` call.
     Asserts: error is None, num_kernels >= 1, non-empty summary text.
  B. `eval_kernel_against_ref(..., enable_msprof=True)` — the full pipeline gate
     (what the server runs). Asserts: compiled + correct, and the metadata the
     gate stamps: msprof_summary non-empty, msprof_num_kernels >= 1, no
     msprof_error.

Requires: an Ascend NPU, torch_npu, triton, and `msprof` on PATH. Run it under
the same env the KernelGYM workers use (CANN set_env.sh sourced), e.g.:

    cd recipe/NPU-kernelGym
    ASCEND_RT_VISIBLE_DEVICES=6 KERNELGYM_ENABLE_MSPROF=1 \
        python tests/test_msprof_integration.py --device 0

Exit code 0 = all checks passed; non-zero = at least one failure.
"""

from __future__ import annotations

import argparse
import os
import sys

# Make `kernelgym` importable when run from anywhere.
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SANDBOX_ROOT = os.path.dirname(_TESTS_DIR)          # recipe/NPU-kernelGym
if _SANDBOX_ROOT not in sys.path:
    sys.path.insert(0, _SANDBOX_ROOT)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from msprof_smoke_kernels import CORRECT_KERNELS  # noqa: E402


def _fail(msg: str) -> str:
    return f"\033[31mFAIL\033[0m {msg}"


def _ok(msg: str) -> str:
    return f"\033[32mPASS\033[0m {msg}"


def run(device: int, only: list[str] | None) -> int:
    # The gate reads this at call time; force it on so layer B actually runs.
    os.environ["KERNELGYM_ENABLE_MSPROF"] = "1"

    import torch
    import torch_npu  # noqa: F401  registers the NPU backend / 'npu' device

    from kernelgym.toolkit.kernelbench.pipeline import eval_kernel_against_ref
    from kernelgym.toolkit.kernelbench.msprof_profile import (
        MSPROF_BIN,
        profile_and_summarize_source,
    )

    import shutil
    if shutil.which(MSPROF_BIN) is None:
        print(_fail(f"'{MSPROF_BIN}' not on PATH — source CANN set_env.sh first, "
                    f"or set MSPROF_BIN to the absolute path. Aborting."))
        return 2

    dev = torch.device(f"npu:{device}")
    torch.npu.set_device(dev)

    kernels = [k for k in CORRECT_KERNELS if not only or k["name"] in only]
    if not kernels:
        print(_fail(f"no kernels matched {only}")); return 2

    failures = 0
    for k in kernels:
        name = k["name"]
        kname = k["triton_kernel_name"]
        print(f"\n===== {name} (kernel: {kname}) =====")

        # ---- Layer A: direct msprof op -------------------------------------
        try:
            res = profile_and_summarize_source(
                kernel_source=k["kernel_code"],
                reference_source=k["reference_code"],
                entry_point=f"{k['entry_point']}New",
                device=device,
            )
        except Exception as e:  # noqa: BLE001 — surface, don't crash the suite
            print(_fail(f"[A] profile_and_summarize_source raised: {e}")); failures += 1; continue

        a_err = res.get("error")
        a_n = res.get("num_kernels", 0)
        a_sum = res.get("summary_text") or ""
        a_names = list((res.get("raw_metrics") or {}).keys())
        if a_err:
            print(_fail(f"[A] msprof error: {a_err}")); failures += 1
        elif a_n < 1:
            print(_fail(f"[A] captured 0 kernels (expected >=1)")); failures += 1
        elif not a_sum.strip():
            print(_fail(f"[A] empty summary_text despite {a_n} kernels")); failures += 1
        else:
            print(_ok(f"[A] msprof captured {a_n} kernels {a_names} in "
                      f"{res.get('msprof_wallclock_sec')}s, summary {len(a_sum)} chars"))

        # ---- Layer B: full pipeline gate -----------------------------------
        try:
            r = eval_kernel_against_ref(
                original_model_src=k["reference_code"],
                custom_model_src=k["kernel_code"],
                entry_point=k["entry_point"],
                device=dev,
                num_correct_trials=5,
                num_perf_trials=10,
                measure_performance=True,
                enable_msprof=True,
                verbose=False,
            )
        except Exception as e:  # noqa: BLE001
            print(_fail(f"[B] eval_kernel_against_ref raised: {e}")); failures += 1; continue

        md = r.metadata or {}
        if not r.compiled:
            print(_fail(f"[B] kernel did not compile: {md.get('runtime_error')}")); failures += 1; continue
        if not r.correctness:
            print(_fail(f"[B] kernel incorrect (test kernel must stay correct): "
                        f"{md.get('runtime_error')}")); failures += 1; continue

        b_err = md.get("msprof_error")
        b_n = md.get("msprof_num_kernels", 0)
        b_sum = md.get("msprof_summary") or ""
        if b_err:
            print(_fail(f"[B] correct kernel but msprof_error: {b_err}")); failures += 1
        elif b_n < 1:
            print(_fail(f"[B] correct kernel but msprof_num_kernels={b_n}")); failures += 1
        elif not b_sum.strip():
            print(_fail(f"[B] correct kernel but empty msprof_summary")); failures += 1
        else:
            print(_ok(f"[B] eval correct + msprof_summary present "
                      f"({b_n} kernels, {len(b_sum)} chars, overhead "
                      f"{md.get('msprof_overhead_sec')}s)"))

    print(f"\n{'='*50}")
    total = 2 * len(kernels)
    if failures:
        print(_fail(f"{failures}/{total} checks failed"))
    else:
        print(_ok(f"all {total} checks passed ({len(kernels)} kernels x 2 layers)"))
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=0,
                    help="local NPU index (after ASCEND_RT_VISIBLE_DEVICES). Default 0.")
    ap.add_argument("--kernels", nargs="*", default=None,
                    help="subset of kernel names to run (default: all)")
    args = ap.parse_args()
    return run(args.device, args.kernels)


if __name__ == "__main__":
    raise SystemExit(main())
