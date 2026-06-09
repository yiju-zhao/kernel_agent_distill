"""KernelBench evaluation pipeline (task-level, toolkit layer)."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Union
from kernelgym.toolkit.kernelbench.validate_triton_impl import fillKernelExecResult
import torch

from kernelgym.config import settings
from kernelgym.toolkit.kernelbench import triton_detect as detect
from kernelgym.toolkit.kernelbench.exec_types import KernelExecResult, get_error_name, set_seed
from kernelgym.toolkit.kernelbench.loading import (
    graceful_eval_cleanup,
    load_custom_model,
    load_custom_model_with_tempfile,
    load_original_model_and_inputs,
)
from kernelgym.toolkit.kernelbench.correctness import run_and_check_correctness, is_env_true, run_and_check_correctness_fornpukernel
from kernelgym.toolkit.kernelbench.profiling import compute_triton_kernel_coverage, measure_single
from kernelgym.toolkit.kernelbench.timing import (
    get_timing_stats,
    run_profiling_only,
    time_execution_with_cuda_event,
)


def _run_correctness_step(
    original_model,
    custom_model,
    get_inputs,
    metadata: Dict[str, Any],
    num_correct_trials: int,
    verbose: bool,
    seed_num: int,
    device: Union[torch.device, int],
) -> KernelExecResult:
    if verbose:
        print("[Eval] Checking Correctness")
    try:
        if is_env_true("NPUKERNEL_MODE"):
            return run_and_check_correctness_fornpukernel(
                original_model,
                custom_model,
                get_inputs,
                metadata=metadata,
                num_correct_trials=num_correct_trials,
                verbose=verbose,
                seed=seed_num,
                device=device,
            )
        else:
            return run_and_check_correctness(
                original_model,
                custom_model,
                get_inputs,
                metadata=metadata,
                num_correct_trials=num_correct_trials,
                verbose=verbose,
                seed=seed_num,
                device=device,
            )
    except Exception as e:
        metadata["runtime_error"] = e
        metadata["runtime_error_name"] = get_error_name(e)
        return KernelExecResult(compiled=True, correctness=False, metadata=metadata)


def _run_triton_detection_step(
    *,
    enable_triton_detection: bool,
    is_triton: bool,
    kernel_exec_result: KernelExecResult,
    custom_model,
    custom_model_src: str,
    get_inputs,
    metadata: Dict[str, Any],
    seed_num: int,
    device: Union[torch.device, int],
    verbose: bool,
    backend: str,
):
    if not enable_triton_detection:
        return False
    try:
        print("Begin Triton usage detection")
        if kernel_exec_result and kernel_exec_result.correctness:
            torch.npu.synchronize(device=device)
            set_seed(seed_num)
            inputs = get_inputs()
            inputs = [
                x.npu(device=device) if isinstance(x, torch.Tensor) else x
                for x in inputs
            ]
            model_new = custom_model.npu(device=device)
            torch.npu.synchronize(device=device)

            used, matches = detect.detect_triton_usage_for_module(
                model_new,
                *inputs,
                warmup=1,
                steps=1,
                use_npu=True,
                return_matches=True,
            )
            metadata["triton_profiler_used"] = used
            metadata["triton_profiler_matches"] = matches
            print(f"Triton usage detection result: {used}")
            print(f"Triton usage detection matches: {matches}")
            if not used and is_triton:
                print(
                    "[Eval] Backend is 'triton' but no Triton usage detected, marking as decoy"
                )
                kernel_exec_result.decoy_kernel = True
                kernel_exec_result.runtime = -1.0
                return True
                if not used:
                    print(
                        f"[Eval] No Triton usage detected, but backend is '{backend}', continuing to performance measurement"
                    )
        if is_env_true("ORIGIN_MODE") == False:
            fillKernelExecResult(kernel_exec_result, custom_model_src)
    except Exception as e:
        if verbose:
            print(f"[Eval] Error in Triton usage detection: {e}")
        metadata["error_in_triton_detection"] = e
    return False


def _run_performance_step(
    *,
    kernel_exec_result: KernelExecResult,
    custom_model,
    get_inputs,
    metadata: Dict[str, Any],
    num_perf_trials: int,
    verbose: bool,
    seed_num: int,
    device: Union[torch.device, int],
    enable_profiling: bool,
):
    try:
        if kernel_exec_result and kernel_exec_result.correctness:
            if verbose:
                print("[Eval] Measuring Performance as Sample is Correct")

            torch.npu.synchronize(device=device)
            set_seed(seed_num)
            inputs = get_inputs()
            inputs = [
                x.npu(device=device) if isinstance(x, torch.Tensor) else x
                for x in inputs
            ]
            model_new = custom_model.npu(device=device)
            torch.npu.synchronize(device=device)

            impl_operators, impl_latency_ms, impl_peak_memory = measure_single(
                model_new,
                inputs,
                warmup=3,
                repeats=num_perf_trials,
                profile_name=f"model_new_profile_case",
                device=device
            )

            kernel_exec_result.runtime = impl_latency_ms
            kernel_exec_result.metadata['kernels'] = impl_operators
            kernel_exec_result.metadata['peak_memory_mb'] = impl_peak_memory
    except Exception as e:
        if verbose:
            print(f"[Eval] Error in Measuring Performance: {e}")
        kernel_exec_result.metadata["error_during_performance"] = e


def _maybe_run_msprof_profile(
    *,
    kernel_exec_result: KernelExecResult,
    original_model_src: Optional[str],
    custom_model_src: Optional[str],
    entry_point: str,
    device: Union[torch.device, int],
    verbose: bool,
    enable_msprof: Optional[bool] = None,
) -> None:
    """If msprof is enabled and the kernel passed correctness, run a `msprof op`
    profile pass and attach a text summary to `kernel_exec_result.metadata`.

    Gating layers (any False stops the run):
      1. `enable_msprof` kwarg (explicit per-call override from the trainer):
         - False     -> skip (turns 1+; msprof is too slow to run every turn)
         - True/None -> fall through to env check
      2. `KERNELGYM_ENABLE_MSPROF` env var = 1: required (global on/off).
      3. Kernel correctness: required (profiling a broken kernel is useless).
      4. Not a decoy: a decoy can be numerically correct yet cheat (forbidden
         torch ops), so `correctness` alone doesn't exclude it — skip explicitly.

    First-turn gating is the trainer's responsibility: the async agent loop sets
    enable_msprof=True only on turn 0 of multi-turn rollout, False otherwise.
    Runs AFTER the perf step so msprof's replay overhead never distorts the
    timed Fast@p measurement.
    """
    # Always-on, greppable gate marker (NOT verbose-gated) so the eval logs show
    # whether/why msprof ran on each kernel. Grep with: grep '\[MSPROF-GATE\]'.
    env_on = os.environ.get("KERNELGYM_ENABLE_MSPROF", "0") == "1"
    correct = bool(kernel_exec_result and kernel_exec_result.correctness)
    decoy = bool(kernel_exec_result and getattr(kernel_exec_result, "decoy_kernel", False))
    print(
        f"[MSPROF-GATE] enable_msprof={enable_msprof} env_on={env_on} "
        f"correctness={correct} decoy={decoy} has_src={bool(custom_model_src)}",
        flush=True,
    )

    # Per-call override: False explicitly disables.
    if enable_msprof is False:
        print("[MSPROF-GATE] skip: per-call enable_msprof=False (non-turn-0)", flush=True)
        return
    if not env_on:
        print("[MSPROF-GATE] skip: KERNELGYM_ENABLE_MSPROF != 1", flush=True)
        return
    if not correct:
        print("[MSPROF-GATE] skip: kernel not correct", flush=True)
        return
    # A decoy kernel can be numerically correct yet cheat (forbidden torch ops /
    # Type-3 degradation): fillKernelExecResult sets decoy_kernel=True but leaves
    # correctness=True, so the correctness check above does NOT catch it. Skip —
    # profiling a cheating kernel wastes ~30s and feeds back a misleading summary.
    if decoy:
        print("[MSPROF-GATE] skip: decoy kernel (correct but cheating)", flush=True)
        return
    if not custom_model_src:
        print("[MSPROF-GATE] skip: no kernel source", flush=True)
        return
    try:
        from kernelgym.toolkit.kernelbench.msprof_profile import profile_and_summarize_source
    except Exception as e:
        print(f"[MSPROF-GATE] skip: import failed: {e}", flush=True)
        return

    device_idx = device.index if isinstance(device, torch.device) else int(device or 0)
    print(f"[MSPROF-GATE] running msprof op profile (device={device_idx})...", flush=True)
    try:
        result = profile_and_summarize_source(
            kernel_source=custom_model_src,
            reference_source=original_model_src,
            entry_point=f"{entry_point}New",
            device=device_idx,
        )
    except Exception as e:
        # Log-only: the crash is visible in the gym log; we deliberately do NOT
        # stash it in metadata (kept clean — see below).
        print(f"[MSPROF-GATE] crashed: {e}", flush=True)
        return

    # Stamp ONLY msprof_summary into metadata (the workflow promotes it to the
    # top level for the model). num_kernels / overhead_sec / error are diagnostics
    # — they're emitted to the gym log via the [MSPROF-GATE] line below and are
    # intentionally NOT written to metadata, to keep both metadata and the
    # model-facing feedback free of msprof noise.
    if isinstance(kernel_exec_result.metadata, dict):
        kernel_exec_result.metadata["msprof_summary"] = result.get("summary_text") or ""
    profiled = list((result.get("raw_metrics") or {}).keys())
    print(
        f"[MSPROF-GATE] done in {result.get('msprof_wallclock_sec')}s, "
        f"captured {result.get('num_kernels')} kernels"
        + (f" {profiled}" if profiled else "")
        + (f", error={result.get('error')}" if result.get('error') else ""),
        flush=True,
    )


def eval_kernel_against_ref(
    original_model_src: str,
    custom_model_src: str,
    seed_num: int = 42,
    num_correct_trials: int = 1,
    num_perf_trials: int = 10,
    verbose: bool = True,
    measure_performance: bool = True,
    build_dir: os.PathLike = None,
    device: Union[torch.device, int] = (
        torch.npu.current_device() if torch.npu.is_available() else None
    ),
    backend: str = "cuda",
    entry_point: str = "Model",
    enable_profiling: bool = True,
    enable_triton_detection: bool = True,
    backend_adapter: Optional[Any] = None,
    enable_msprof: Optional[bool] = None,
) -> KernelExecResult:
    assert torch.npu.is_available(), "CUDA is not available, cannot run Eval"
    torch.set_printoptions(
        precision=4,
        threshold=10,
        edgeitems=3,
        linewidth=80,
    )

    torch.npu.set_device(device)
    is_triton = backend == "triton"
    metadata: Dict[str, Any] = {}
    metadata["hardware"] = torch.npu.get_device_name()
    metadata["device"] = str(device)

    if is_triton:
        if isinstance(device, int):
            device_num = device
        elif isinstance(device, torch.device):
            assert device.type == "npu", "CUDA is not availible on device, cannot run Eval"
            device_num = device.index
        else:
            raise ValueError(f"device must be an int or torch.device, got {type(device)}")
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(device_num)
    context = {}

    if verbose:
        print(f"[Eval] Start Evalulation! on device: {device}")
        print("[Eval] Loading Original Model")

    Model, get_init_inputs, get_inputs = load_original_model_and_inputs(
        original_model_src, context, entry_point
    )
    set_seed(seed_num)
    init_inputs = get_init_inputs()
    init_inputs = [
        x.npu(device=device) if isinstance(x, torch.Tensor) else x for x in init_inputs
    ]

    print(f"[DEBUG] init inputs: {init_inputs}")

    if (
        len(init_inputs) > 1
        and hasattr(init_inputs[0], "__len__")
        and not isinstance(init_inputs[0], (str, torch.Tensor))
        and len(init_inputs[0]) == 0
    ):
        init_inputs = init_inputs[1]

    with torch.no_grad():
        set_seed(seed_num)

        if type(init_inputs) == list:
            original_model = Model(*init_inputs)
        else:
            original_model = Model(**init_inputs)

        assert hasattr(original_model, "forward")
        if verbose:
            print("[Eval] Original Model Loaded")
    if verbose:
        print("[Eval] Loading and Compiling New Model with Custom CUDA Kernel")

    tempfile_handle = None
    backend_handle = None
    backend_session = None

    def _cleanup():
        if backend_session is not None:
            backend_session.close()
            return
        if backend_adapter is not None and backend_handle is not None:
            backend_adapter.cleanup(backend_handle)
            return
        graceful_eval_cleanup(context, device, tempfile_handle)

    try:
        os.environ["TORCH_USE_CUDA_DSA"] = "1"
        if backend_adapter is not None:
            artifact = backend_adapter.compile(
                custom_model_src,
                device=device,
                backend=backend,
                entry_point=f"{entry_point}New",
                build_dir=build_dir,
            )
            if not artifact.get("compiled"):
                error = artifact.get("error", "Unknown compile error")
                if "lock" in str(error) or "No such file or directory" in str(error):
                    print(
                        f"[Eval] Lock file error during compilation, Please retry. Error: {error}"
                    )
                    _cleanup()
                    return None
                metadata["compilation_error_name"] = "compile_error"
                metadata["compilation_error"] = error
                _cleanup()
                return KernelExecResult(compiled=False, metadata=metadata)

            backend_handle = backend_adapter.load(
                artifact,
                device=device,
                context=context,
                build_dir=build_dir,
            )
            backend_session = backend_adapter.open_session(backend_handle, device=device)
            tempfile_handle = backend_handle.get("tempfile_handle")
        else:
            if is_triton:
                ModelNew, tempfile_handle = load_custom_model_with_tempfile(
                    custom_model_src, entry_point=f"{entry_point}New"
                )
                if verbose:
                    print("[Eval] Model with Triton Loaded")
            else:
                ModelNew = load_custom_model(custom_model_src, context, build_dir)
        torch.npu.synchronize(device=device)
    except Exception as e:
        print(
            f"Failed to compile custom CUDA kernel: Record as compilation failure. \nError: {e}"
        )

        if "lock" in str(e) or "No such file or directory" in str(e):
            print(
                f"[Eval] Lock file error during compilation, Please retry. Error: {e}"
            )
            _cleanup()
            return None
        metadata["compilation_error_name"] = get_error_name(e)
        metadata["compilation_error"] = e
        _cleanup()
        return KernelExecResult(compiled=False, metadata=metadata)

    try:
        def _create_custom_model():
            if backend_session is not None:
                return backend_session.create_model(
                    init_inputs,
                    no_grad=True,
                    synchronize=False,
                )
            if type(init_inputs) == list:
                return ModelNew(*init_inputs)
            return ModelNew(**init_inputs)

        with torch.no_grad():
            set_seed(seed_num)
            custom_model = _create_custom_model()

            assert hasattr(custom_model, "forward")
            torch.npu.synchronize(device=device)
        if verbose:
            print("[Eval] New Model with Custom CUDA Kernel Loaded")
    except RuntimeError as e:
        print(
            "Failed to load custom CUDA kernel; Compiled but not able to run, count as runtime error. \n"
            f"Error: {e}"
        )
        _cleanup()
        metadata["runtime_error"] = e
        metadata["runtime_error_name"] = get_error_name(e)
        return KernelExecResult(compiled=True, correctness=False, metadata=metadata)

    kernel_exec_result = None

    kernel_exec_result = _run_correctness_step(
        original_model,
        custom_model,
        get_inputs,
        metadata,
        num_correct_trials,
        verbose,
        seed_num,
        device,
    )

    print(f"enable_triton_detection={enable_triton_detection}")
    decoy_detected = _run_triton_detection_step(
        enable_triton_detection=enable_triton_detection,
        is_triton=is_triton,
        kernel_exec_result=kernel_exec_result,
        custom_model=custom_model,
        custom_model_src = custom_model_src,
        get_inputs=get_inputs,
        metadata=metadata,
        seed_num=seed_num,
        device=device,
        verbose=verbose,
        backend=backend,
    )
    if decoy_detected:
        _cleanup()
        return kernel_exec_result

    if measure_performance:
        _run_performance_step(
            kernel_exec_result=kernel_exec_result,
            custom_model=custom_model,
            get_inputs=get_inputs,
            metadata=metadata,
            num_perf_trials=num_perf_trials,
            verbose=verbose,
            seed_num=seed_num,
            device=device,
            enable_profiling=enable_profiling,
        )

    # msprof op detailed per-AI-core profiling — AFTER the timed perf step so its
    # replay overhead never distorts the Fast@p measurement. Gated (per-call +
    # env var + correctness); attaches metadata["msprof_summary"] when it runs.
    _maybe_run_msprof_profile(
        kernel_exec_result=kernel_exec_result,
        original_model_src=original_model_src,
        custom_model_src=custom_model_src,
        entry_point=entry_point,
        device=device,
        verbose=verbose,
        enable_msprof=enable_msprof,
    )

    _cleanup()
    return kernel_exec_result




def eval_reference_only(
    original_model_src: str,
    seed_num: int = 42,
    num_perf_trials: int = 10,
    verbose: bool = False,
    device: Union[torch.device, int] = (
        torch.npu.current_device() if torch.npu.is_available() else None
    ),
    entry_point: str = "Model",
    reference_backend: Optional[str] = None,
    backend_adapter: Optional[Any] = None,
) -> KernelExecResult:
    assert torch.npu.is_available(), "NPU is not available, cannot run Eval"
    torch.set_printoptions(
        precision=4,
        threshold=10,
        edgeitems=3,
        linewidth=80,
    )

    torch.npu.set_device(device)
    metadata: Dict[str, Any] = {}
    metadata["hardware"] = torch.npu.get_device_name(device)
    metadata["device"] = str(device)

    context: Dict[str, Any] = {}

    if verbose:
        print(f"[Eval] Start Evaluation! on device: {device}")
        print("[Eval] Loading Original Model")

    try:
        Model, get_init_inputs, get_inputs = load_original_model_and_inputs(
            original_model_src, context, entry_point
        )
        set_seed(seed_num)
        init_inputs = get_init_inputs()
        init_inputs = [
            x.npu(device=device) if isinstance(x, torch.Tensor) else x
            for x in init_inputs
        ]

        with torch.no_grad():
            set_seed(seed_num)
            if type(init_inputs) == list:
                original_model = Model(*init_inputs)
            else:
                original_model = Model(**init_inputs)
            assert hasattr(original_model, "forward")
        if verbose:
            print("[Eval] Original Model Loaded")

    except Exception as e:
        print(f"Failed to load original model: {e}")
        metadata["model_load_error"] = e
        metadata["model_load_error_name"] = get_error_name(e)
        return KernelExecResult(compiled=False, correctness=False, metadata=metadata)

    kernel_exec_result = KernelExecResult(compiled=True, correctness=True, metadata=metadata)

    try:
        if verbose:
            print("[Eval] Measuring Performance of Original Model")

        torch.npu.synchronize(device=device)
        set_seed(seed_num)
        inputs = get_inputs()
        inputs = [
            x.npu(device=device) if isinstance(x, torch.Tensor) else x
            for x in inputs
        ]
        model = original_model.npu(device=device)
        if reference_backend:
            backend_name = reference_backend.lower()
            metadata["reference_backend"] = backend_name
            print(f"[Eval] reference_backend={backend_name}")
            if backend_name in ("torch_compile", "torch-compile", "compile"):
                try:
                    if not hasattr(torch, "compile"):
                        raise RuntimeError("torch.compile is not available")
                    model = torch.compile(model)
                    metadata["reference_backend_compiled"] = True
                    print("[Eval] torch.compile succeeded")
                except Exception as e:
                    metadata["reference_backend_error"] = str(e)
                    print(f"[Eval] torch.compile failed: {e}")
                    return KernelExecResult(compiled=False, correctness=False, metadata=metadata)
        torch.npu.synchronize(device=device)

        impl_operators, impl_latency_ms, impl_peak_memory = measure_single(
            model,
            inputs,
            warmup=3,
            repeats=num_perf_trials,
            profile_name=f"model_profile_case",
            device=device
        )

        kernel_exec_result.runtime = impl_latency_ms
        kernel_exec_result.runtime = impl_latency_ms
        kernel_exec_result.metadata['kernels'] = impl_operators
        kernel_exec_result.metadata['peak_memory'] = impl_peak_memory
        if verbose:
            print(f"[Eval] Performance Stats: {impl_latency_ms}")
        kernel_exec_result.runtime = impl_latency_ms
        kernel_exec_result.runtime_stats = {"operators": impl_operators, "peak_memory": impl_peak_memory}
    except Exception as e:
        if verbose:
            print(f"[Eval] Error in Measuring Performance: {e}")
        kernel_exec_result.metadata["error_during_performance"] = e

    graceful_eval_cleanup(context, device, None)
    return kernel_exec_result
