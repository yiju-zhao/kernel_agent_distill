"""Ascend `msprof op` integration for richer per-kernel feedback (NPU port).

Ascend analog of `ncu_profile.py`. Runs `msprof op` against a small runner
script that imports the kernel source as a module, builds inputs, and invokes
the forward pass once. Parses the per-block CSV output `msprof op` writes to a
directory and builds a compact human-readable summary suitable for embedding
in the next-turn prompt fed back to the RL agent.

Key differences from the NVIDIA / NCU version, and why:

1. **`--kernel-name` targets the custom Triton kernel.** `msprof op` only
   profiles operators whose name matches `--kernel-name` (prefix match,
   multiple joined with "|"); without it, ONLY THE FIRST scheduled operator
   is profiled. Since `ModelNew.forward` usually runs torch ops (e.g. a
   reference `x0 + x1`) before the custom kernel, we must extract the
   `@triton.jit` function name(s) from the source and pass them explicitly,
   or the wrong op gets profiled. See `_extract_triton_kernel_names`.

2. **`--launch-count` defaults to 1.** Even with a multi-name `--kernel-name`,
   `msprof op` stops after collecting ONE operator unless `--launch-count` is
   raised (range 1..100). We size it to the number of kernels we expect.

3. **No manual warmup.** `msprof op` performs its own warmup/replay of the
   targeted operator, so the runner just launches the forward pass once.
   (The NCU runner warmed up explicitly; here a warmup would only waste a
   launch slot — and could steal the profile slot if `--kernel-name` were
   omitted.)

4. **No `sudo`.** Unlike NCU, `msprof op` does not need elevated GPU-counter
   access.

5. **Output is a directory of CSVs, not stdout.** We point `--output` at a
   temp dir and read `OpBasicInfo.csv` + the per-block metric CSVs back.
   `msprof op` writes one `OPPROF_<ts>_<hash>/` dir; for multiple matched
   operators it nests `<OpName>/<n>/` subdirs. We walk for every
   `OpBasicInfo.csv` and treat each as one profiled kernel instance.

Why source-string input (not callable + pickle): identical reasoning to the
NCU version — pickling dynamically-defined classes (ModelNew) fails on the
receiving side; we write the source to a file and import it under a known
name inside the runner.

Why this is invoked AFTER the regular timing pass: `msprof op` replays the
operator and adds overhead, so it must be kept separate from the timed perf
pass that drives the speedup / Fast@p metric.
"""

from __future__ import annotations

import csv
import glob
import logging
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("kernelgym.toolkit.kernelbench.msprof_profile")

# Ascend 910B AI Core counts — used to convert Block Dim -> occupancy.
# AIC (Cube) and AIV (Vector) are separate cores with separate counts.
ASCEND_910B_AIC_CORES = 24
ASCEND_910B_AIV_CORES = 48

# Cap kernels included in the rendered summary — keep the prompt small.
MAX_KERNELS_IN_SUMMARY = 5

# Hard upper bound on the msprof subprocess wall time (sec). msprof op replays
# the operator, so it is slower than a single NCU pass — give more headroom.
# Observed ~30s for a typical elementwise kernel; 120s leaves room for slower
# ops (large GEMMs, the torch_npu import + triton compile in the runner).
MSPROF_TIMEOUT_SEC = 120

# `--launch-count` upper bound enforced by the tool.
MSPROF_LAUNCH_COUNT_MAX = 100

MSPROF_BIN = os.environ.get("MSPROF_BIN", "msprof")
# The python that actually runs the kernel under msprof. Override for the NPU
# env (e.g. the drkernel-npu venv). msprof op is invoked as:
#   msprof op ... <DEFAULT_PYTHON> <runner.py>
DEFAULT_PYTHON = os.environ.get("MSPROF_PROFILE_PYTHON", "python3")


# --------------------------------------------------------------------------- #
# Triton kernel-name extraction
# --------------------------------------------------------------------------- #

# Matches `@triton.jit` (with or without call args) or a bare `@jit`, optionally
# followed by other stacked decorators, then `def <name>(`.
_JIT_DEF_RE = re.compile(
    r"@(?:triton\.)?jit\b[^\n]*\n"        # the @triton.jit / @jit decorator line
    r"(?:\s*@[^\n]*\n)*"                   # any decorators stacked below it
    r"\s*def\s+([A-Za-z_]\w*)\s*\(",       # def <name>(
    re.MULTILINE,
)


def _extract_triton_kernel_names(kernel_source: str) -> List[str]:
    """Return the names of every `@triton.jit`-decorated function in `source`.

    These are passed to `msprof op --kernel-name` (prefix match) so the custom
    kernel is profiled rather than whatever torch op happens to run first.
    Order-preserving, de-duplicated. Empty if no Triton kernels are found
    (caller then falls back to first-operator profiling).
    """
    seen: Dict[str, None] = {}
    for m in _JIT_DEF_RE.finditer(kernel_source):
        name = m.group(1)
        # msprof --kernel-name only accepts [A-Za-z0-9_]; triton names already
        # satisfy this, but guard anyway.
        if re.fullmatch(r"\w+", name):
            seen.setdefault(name, None)
    return list(seen.keys())


# --------------------------------------------------------------------------- #
# Runner script
# --------------------------------------------------------------------------- #

def _build_runner_script(
    kernel_source: str,
    reference_source: Optional[str],
    entry_point: str,
    device_index: int,
) -> str:
    """Return a self-contained Python program for msprof op to launch.

    The program:
      1. Writes both source strings to temp files inside the child process and
         imports them as modules (avoids re-execing source in __main__).
      2. Builds inputs using `get_inputs()` (from reference if provided, else
         from the kernel module). Inputs are generated on CPU then copied to
         the NPU with `.npu()` — a host->device copy, NOT a compute op, so it
         does not consume the profiled-operator slot.
      3. Builds ModelNew with `get_init_inputs()` if defined.
      4. Runs ONE forward pass (no warmup — msprof op warms/replays itself),
         then forces an NPU sync + a tiny readback so buffers flush before exit.
    """
    import base64
    kernel_b64 = base64.b64encode(kernel_source.encode()).decode()
    ref_b64 = (
        base64.b64encode(reference_source.encode()).decode()
        if reference_source else ""
    )

    return textwrap.dedent(f"""\
        import base64, importlib.util, os, sys, tempfile
        import torch
        import torch_npu  # noqa: F401  (registers the NPU backend)

        # Visibility is restricted to a single NPU via ASCEND_RT_VISIBLE_DEVICES
        # (set by the caller / inherited), so the target is always local index 0.
        device = torch.device("npu:0")
        torch.npu.set_device(device)

        def _import_from_b64(b64_src: str, modname: str):
            src = base64.b64decode(b64_src.encode()).decode()
            fd, path = tempfile.mkstemp(suffix=".py", prefix=modname + "_")
            with os.fdopen(fd, "w") as f:
                f.write(src)
            spec = importlib.util.spec_from_file_location(modname, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, path

        kernel_mod, kernel_path = _import_from_b64({kernel_b64!r}, "kernel_mod")
        ref_b64 = {ref_b64!r}
        if ref_b64:
            ref_mod, ref_path = _import_from_b64(ref_b64, "ref_mod")
            get_inputs = ref_mod.get_inputs
            get_init_inputs = getattr(ref_mod, "get_init_inputs", lambda: [])
        else:
            get_inputs = kernel_mod.get_inputs
            get_init_inputs = getattr(kernel_mod, "get_init_inputs", lambda: [])

        # Generate on CPU, then copy to NPU. The .npu() copy is a host->device
        # memcpy, not an AI-Core compute op, so it does not become "the first
        # operator" that msprof would otherwise grab.
        init_args = get_init_inputs() or []
        inputs = get_inputs()

        def _to_npu(x):
            return x.npu() if isinstance(x, torch.Tensor) else x

        init_args = [_to_npu(a) for a in init_args]
        inputs = [_to_npu(x) for x in inputs]

        ModelNew = getattr(kernel_mod, {entry_point!r})
        model = ModelNew(*init_args).npu()

        # Single forward pass. msprof op handles warmup/replay of the targeted
        # kernel itself; an explicit warmup here would only waste a launch slot.
        torch.npu.synchronize()
        with torch.no_grad():
            out = model(*inputs)
        torch.npu.synchronize()

        # Force buffer flush before process exit.
        if isinstance(out, torch.Tensor):
            _ = out.float().sum().item()
        print("ok")
    """)


# --------------------------------------------------------------------------- #
# msprof op invocation
# --------------------------------------------------------------------------- #

def run_msprof_profile_source(
    kernel_source: str,
    *,
    reference_source: Optional[str] = None,
    entry_point: str = "ModelNew",
    device: int = 0,
    python_bin: str = DEFAULT_PYTHON,
    kernel_names: Optional[List[str]] = None,
    launch_count: Optional[int] = None,
    env_overrides: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], float, Optional[str]]:
    """Profile one forward pass of `ModelNew(*get_init_inputs())(*get_inputs())`.

    Returns (parsed_metrics_dict, wallclock_seconds, error_or_None). On any
    failure → ({}, secs, error_message); profiling is best-effort and must never
    break the reward path.
    """
    start = time.time()

    if kernel_names is None:
        kernel_names = _extract_triton_kernel_names(kernel_source)

    # --launch-count is OPTIONAL and omitted by default — the confirmed-good
    # invocation is `msprof op --output=... --kernel-name=... <app>`. Raise it
    # only when explicitly requested (param or MSPROF_LAUNCH_COUNT env), e.g. for
    # kernels launched more than once. Bounded by the tool's max.
    if launch_count is None and os.environ.get("MSPROF_LAUNCH_COUNT"):
        try:
            launch_count = int(os.environ["MSPROF_LAUNCH_COUNT"])
        except ValueError:
            launch_count = None
    if launch_count is not None:
        launch_count = max(1, min(launch_count, MSPROF_LAUNCH_COUNT_MAX))

    # The runner always targets npu:0; `device` selects the physical NPU via
    # ASCEND_RT_VISIBLE_DEVICES below.
    runner = _build_runner_script(kernel_source, reference_source, entry_point, 0)
    runner_fd, runner_path = tempfile.mkstemp(suffix=".py", prefix="msprof_runner_")
    os.close(runner_fd)
    with open(runner_path, "w") as f:
        f.write(runner)

    out_dir = tempfile.mkdtemp(prefix="msprof_out_")

    try:
        # NOTE: `msprof op` parses options as `--opt=value` (equals-joined), NOT
        # `--opt value` (space-separated). With space-separated args its parser
        # reports "argument --output miss value" and captures nothing. Keep the
        # `=` form.
        cmd = [MSPROF_BIN, "op", f"--output={out_dir}"]
        if launch_count is not None:
            cmd += [f"--launch-count={launch_count}"]
        # Omit --kernel-name only if we found no triton kernels — then msprof
        # falls back to profiling the first scheduled operator.
        if kernel_names:
            cmd += [f"--kernel-name={'|'.join(kernel_names)}"]
        # Omit --aic-metrics so msprof emits the full metric set (all CSVs).
        cmd += [python_bin, runner_path]

        env = os.environ.copy()
        # If the parent already restricted device visibility (e.g. the eval
        # pipeline sets ASCEND_RT_VISIBLE_DEVICES to a single device), inherit
        # it — the target is then local index 0. Otherwise expose `device`.
        if not env.get("ASCEND_RT_VISIBLE_DEVICES"):
            env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
        if env_overrides:
            env.update(env_overrides)

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=MSPROF_TIMEOUT_SEC,
                env=env,
            )
        except subprocess.TimeoutExpired:
            err = f"timed out after {MSPROF_TIMEOUT_SEC}s"
            logger.warning(f"[msprof] {err}")
            return {}, time.time() - start, err
        except FileNotFoundError:
            err = f"binary not found on PATH: {MSPROF_BIN!r} (cmd[0])"
            logger.warning(f"[msprof] {err}")
            return {}, time.time() - start, err

        if proc.returncode != 0:
            err = (f"exit={proc.returncode}; cmd={' '.join(cmd[:6])}...; "
                   f"stderr-tail: {(proc.stderr or '')[-600:]}")
            logger.warning(f"[msprof] {err}")
            return {}, time.time() - start, err

        data = _parse_msprof_dir(out_dir)
        if not data:
            # msprof exited 0 but we found no OpBasicInfo.csv — surface why.
            try:
                listing = ", ".join(sorted(os.listdir(out_dir))) or "(empty)"
            except OSError:
                listing = "(unreadable)"
            err = (f"exit=0 but no kernels parsed; kernel_names={kernel_names}; "
                   f"out_dir contents=[{listing}]; stdout-tail: {(proc.stdout or '')[-400:]}")
            logger.warning(f"[msprof] {err}")
            return {}, time.time() - start, err

        return data, time.time() - start, None

    finally:
        for path in (runner_path,):
            try:
                os.unlink(path)
            except OSError:
                pass
        shutil.rmtree(out_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# CSV parsing
# --------------------------------------------------------------------------- #

def _to_float(raw: Any) -> Optional[float]:
    """Parse a msprof CSV cell to float; NA / blank / non-numeric -> None."""
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "")
    if s == "" or s.upper() == "NA":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _mean(vals: List[Optional[float]]) -> Optional[float]:
    nums = [v for v in vals if v is not None]
    return sum(nums) / len(nums) if nums else None


def _col_mean(rows: List[Dict[str, str]], col: str) -> Optional[float]:
    return _mean([_to_float(r.get(col)) for r in rows])


def _parse_op_dir(op_dir: str) -> Optional[Dict[str, Any]]:
    """Parse a single profiled-operator directory into {name, type, metrics}.

    Reads only the metrics we present: compute pipe ratios (PipeUtilization),
    memory bandwidth-usage rates (Memory), and L2 hit rates (L2Cache). AIC
    (Cube) and AIV (Vector) values are kept SEPARATE because they are separate
    cores. Per-block rows are aggregated to one value per metric via `_col_mean`.
    OpBasicInfo supplies the op-level name / type / duration / block dim.
    """
    basic_rows = _read_csv_rows(os.path.join(op_dir, "OpBasicInfo.csv"))
    if not basic_rows:
        return None
    b = basic_rows[0]
    name = (b.get("Op Name") or "").strip()
    if not name:
        return None

    pipe = _read_csv_rows(os.path.join(op_dir, "PipeUtilization.csv"))
    mem = _read_csv_rows(os.path.join(op_dir, "Memory.csv"))
    l2 = _read_csv_rows(os.path.join(op_dir, "L2Cache.csv"))

    metrics: Dict[str, Optional[float]] = {
        # Op-level (OpBasicInfo)
        "task_duration_us": _to_float(b.get("Task Duration(us)")),
        "block_dim": _to_float(b.get("Block Dim")),
        # Compute pipe utilization (fraction 0..1), separate per core.
        "aic_cube_ratio": _col_mean(pipe, "aic_cube_ratio"),    # Cube core
        "aiv_vec_ratio": _col_mean(pipe, "aiv_vec_ratio"),      # Vector core
        # Memory-movement pipe utilization (fraction 0..1). Compared against the
        # compute ratio to decide compute- vs memory-bound (see _roofline).
        "aiv_mte2_ratio": _col_mean(pipe, "aiv_mte2_ratio"),        # AIV load (GM->UB)
        "aiv_mte3_ratio": _col_mean(pipe, "aiv_mte3_ratio"),        # AIV store (UB->GM)
        "aic_mte2_ratio": _col_mean(pipe, "aic_mte2_ratio"),        # AIC load
        "aic_fixpipe_ratio": _col_mean(pipe, "aic_fixpipe_ratio"),  # AIC store (fixpipe)
        # Memory bandwidth usage (% of peak). AIC = GM<->L1/L0C path,
        # AIV = GM<->UB path. Load vs store kept separate; averaged at render.
        "gm_to_l1_usage": _col_mean(mem, "GM_to_L1_bw_usage_rate(%)"),    # AIC load
        "l0c_to_gm_usage": _col_mean(mem, "L0C_to_GM_bw_usage_rate(%)"),  # AIC store
        "gm_to_ub_usage": _col_mean(mem, "GM_to_UB_bw_usage_rate(%)"),    # AIV load
        "ub_to_gm_usage": _col_mean(mem, "UB_to_GM_bw_usage_rate(%)"),    # AIV store
        # L2 cache total hit rate (%), separate per core.
        "aic_l2_hit": _col_mean(l2, "aic_total_hit_rate(%)"),
        "aiv_l2_hit": _col_mean(l2, "aiv_total_hit_rate(%)"),
    }
    return {
        "name": name,
        "op_type": (b.get("Op Type") or "").strip(),
        "duration_us": metrics["task_duration_us"] or 0.0,
        "metrics": metrics,
    }


def _parse_msprof_dir(output_dir: str) -> Dict[str, Any]:
    """Walk the msprof op output dir; return {op_index: {name, op_type, ...}}.

    Each `OpBasicInfo.csv` found (whether at the top of the OPPROF dir or under
    `<OpName>/<n>/` subdirs for multiple operators) is one profiled kernel
    instance.
    """
    basic_files = glob.glob(
        os.path.join(output_dir, "**", "OpBasicInfo.csv"), recursive=True
    )
    out: Dict[str, Any] = {}
    for i, bf in enumerate(sorted(basic_files)):
        parsed = _parse_op_dir(os.path.dirname(bf))
        if parsed is not None:
            out[str(i)] = parsed
    return out


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def _shorten(name: str, max_len: int = 90) -> str:
    if len(name) <= max_len:
        return name
    return name[:max_len] + "..."


def _pct(x: Optional[float]) -> float:
    """A 0..1 ratio -> percent. None -> 0."""
    return (x or 0.0) * 100.0


def _fmt_pct(x: Optional[float]) -> str:
    """Format an already-percent value; None -> 'n/a'."""
    return f"{x:.0f}%" if x is not None else "n/a"


def _avg_present(*vals: Optional[float]) -> Optional[float]:
    """Mean of the non-None values; None if all are None."""
    present = [v for v in vals if v is not None]
    return sum(present) / len(present) if present else None


# Hint thresholds (pipe-active fractions, 0..1).
HINT_COMPUTE_MIN_RATIO = 0.50    # compute pipe below this -> "too low"
HINT_LOAD_MIN_RATIO = 0.60       # mte2 (load) pipe below this -> "too low"


def _bound_metrics(
    op_type: str, m: Dict[str, Optional[float]]
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """(compute, load, store) pipe ratios for the core that defines bound-ness:
    AIV for vector ops; AIC for cube / mix / unknown ops."""
    if op_type in ("vector", "vec"):
        return (m.get("aiv_vec_ratio"), m.get("aiv_mte2_ratio"), m.get("aiv_mte3_ratio"))
    return (m.get("aic_cube_ratio"), m.get("aic_mte2_ratio"), m.get("aic_fixpipe_ratio"))


def _is_memory_bound(op_type: str, m: Dict[str, Optional[float]]) -> bool:
    """memory-bound iff load or store pipe activity exceeds compute pipe."""
    compute, load, store = _bound_metrics(op_type, m)
    if compute is None and load is None and store is None:
        return False
    return max(load or 0.0, store or 0.0) > (compute or 0.0)


def _roofline(op_type: str, m: Dict[str, Optional[float]]) -> Optional[str]:
    """Op-level compute- vs memory-bound classification.

    Compares memory-pipe activity against compute-pipe activity (pipe-active
    time fractions, NOT bandwidth-usage %); see `_bound_metrics`. Returns None
    if the relevant metrics are all absent.
    """
    compute, load, store = _bound_metrics(op_type, m)
    if compute is None and load is None and store is None:
        return None
    c = (compute or 0.0) * 100.0
    mem = max(load or 0.0, store or 0.0) * 100.0
    if mem > c:
        return f"memory-bound (load/store pipe {mem:.0f}% > compute pipe {c:.0f}%)"
    return f"compute-bound (compute pipe {c:.0f}% >= load/store pipe {mem:.0f}%)"


def _hints(op_type: str, m: Dict[str, Optional[float]]) -> List[str]:
    """Rule-based optimization hints from the pipe ratios + occupancy.

    1. occupancy != 100% (block dim != core count) -> under-utilized.
    2. compute pipe < 50% OR memory-bound -> consider kernel fusion.
    3. load (mte2) pipe < 60% -> consider ping-pong / multi-buffering.
    """
    is_vec = op_type in ("vector", "vec")
    optimal_bd = ASCEND_910B_AIV_CORES if is_vec else ASCEND_910B_AIC_CORES
    op_label = "vector" if is_vec else ("mix" if op_type == "mix" else "cube")
    compute, load, _store = _bound_metrics(op_type, m)
    bd = m.get("block_dim")

    hints: List[str] = []

    if bd is not None:
        b = int(bd)
        if b < optimal_bd:
            hints.append(
                f"under-utilized — grid size is {b}; it is recommended be ({optimal_bd}, ) "
                f"for {op_label} kernels for optimal occupancy"
            )
        elif b > optimal_bd:
            hints.append(
                f"grid size is too large ({b}); it is recommended to be ({optimal_bd}, ) "
                f"for {op_label} kernels"
            )
    if (compute is not None and compute < HINT_COMPUTE_MIN_RATIO) \
            or _is_memory_bound(op_type, m):
        hints.append(
            "compute pipe activity too low or memory-bound — consider kernel fusion"
        )
    if load is not None and load < HINT_LOAD_MIN_RATIO:
        hints.append(
            "memory pipe activity too low — consider ping-pong / multi-buffering"
        )

    return hints


# Each metric is passed as a (value, raw_msprof_column_name) pair so the
# rendered summary reports both the friendly label and the underlying metric
# name — the model may want to reason about the exact metric.
MetricPair = Tuple[Optional[float], str]


def _render_core(
    label: str,
    compute_label: str,
    compute: MetricPair,      # vec / cube pipe ratio (0..1)
    load_pipe: MetricPair,    # mte load pipe ratio (0..1)
    store_pipe: MetricPair,   # mte / fixpipe store pipe ratio (0..1)
    load_bw: MetricPair,      # bandwidth usage % (load)
    store_bw: MetricPair,     # bandwidth usage % (store)
    cache: MetricPair,        # L2 hit rate %
    block_dim: float,
    n_cores: int,
) -> List[str]:
    """Render one core's (AIC or AIV) block of the summary.

    Shows compute pipe ratio, memory pipe ratios (load/store), memory bandwidth
    usage, L2 hit, and occupancy — each annotated with its raw msprof column
    name in brackets. These are all surfaced (and live in raw_metrics) for
    later hint rules.
    """
    (cval, cname) = compute
    (lpval, lpname) = load_pipe
    (spval, spname) = store_pipe
    (lbval, lbname) = load_bw
    (sbval, sbname) = store_bw
    (chval, chname) = cache

    compute_pct = _pct(cval) if cval is not None else None
    load_pipe_pct = _pct(lpval) if lpval is not None else None
    store_pipe_pct = _pct(spval) if spval is not None else None
    mem_bw_pct = _avg_present(lbval, sbval)
    occ = (100.0 * block_dim / n_cores) if (block_dim and n_cores) else None
    return [
        f"    [{label}]",
        f"        compute pipe ({compute_label})  {_fmt_pct(compute_pct)}   [{cname}]",
        f"        memory pipe   load {_fmt_pct(load_pipe_pct)} [{lpname}] / "
        f"store {_fmt_pct(store_pipe_pct)} [{spname}]",
        f"        memory bandwidth  {_fmt_pct(mem_bw_pct)}   "
        f"(load {_fmt_pct(lbval)} [{lbname}] / store {_fmt_pct(sbval)} [{sbname}])",
        f"        L2 cache hit  {_fmt_pct(chval)}   [{chname}]",
        f"        occupancy  {_fmt_pct(occ)}   "
        f"(block_dim {int(block_dim or 0)} / {n_cores} cores)",
    ]


def build_msprof_summary(msprof_data: Dict[str, Any]) -> str:
    if not msprof_data:
        return ""

    kernels = list(msprof_data.values())
    kernels.sort(key=lambda k: k.get("duration_us", 0.0), reverse=True)
    kernels = kernels[:MAX_KERNELS_IN_SUMMARY]
    total = sum(k.get("duration_us", 0.0) for k in kernels) or 1.0

    lines = [
        "=== msprof op summary (top kernels by AI Core time) ===",
        "Hardware: Ascend 910B — AI Core = Cube (AIC, x24) + Vector (AIV, x48) units",
        "",
    ]
    for i, k in enumerate(kernels, 1):
        m = k["metrics"]
        op_type = (k.get("op_type") or "").strip().lower()
        dur = k.get("duration_us", 0.0)
        dur_pct = 100.0 * dur / total
        bd = m.get("block_dim") or 0.0

        # Present AIC for cube, AIV for vector, both for mix. Unknown op type:
        # show whichever core actually has compute data.
        show_aic = op_type in ("cube", "mix")
        show_aiv = op_type in ("vector", "vec", "mix")
        if not (show_aic or show_aiv):
            show_aic = m.get("aic_cube_ratio") is not None
            show_aiv = m.get("aiv_vec_ratio") is not None

        lines.append(f"[{i}] {_shorten(k['name'])}  ({op_type or 'op'})")
        lines.append(f"    Time: {dur:.2f} us ({dur_pct:.0f}% of profiled)")
        rl = _roofline(op_type, m)
        if rl:
            lines.append(f"    Roofline: {rl}")
        if show_aic:
            lines += _render_core(
                "AIC — Cube core", "cube",
                (m.get("aic_cube_ratio"), "aic_cube_ratio"),
                (m.get("aic_mte2_ratio"), "aic_mte2_ratio"),
                (m.get("aic_fixpipe_ratio"), "aic_fixpipe_ratio"),
                (m.get("gm_to_l1_usage"), "GM_to_L1_bw_usage_rate(%)"),
                (m.get("l0c_to_gm_usage"), "L0C_to_GM_bw_usage_rate(%)"),
                (m.get("aic_l2_hit"), "aic_total_hit_rate(%)"),
                bd, ASCEND_910B_AIC_CORES,
            )
        if show_aiv:
            lines += _render_core(
                "AIV — Vector core", "vector",
                (m.get("aiv_vec_ratio"), "aiv_vec_ratio"),
                (m.get("aiv_mte2_ratio"), "aiv_mte2_ratio"),
                (m.get("aiv_mte3_ratio"), "aiv_mte3_ratio"),
                (m.get("gm_to_ub_usage"), "GM_to_UB_bw_usage_rate(%)"),
                (m.get("ub_to_gm_usage"), "UB_to_GM_bw_usage_rate(%)"),
                (m.get("aiv_l2_hit"), "aiv_total_hit_rate(%)"),
                bd, ASCEND_910B_AIV_CORES,
            )
        hints = _hints(op_type, m)
        if hints:
            lines.append("    Hints:")
            lines += [f"      - {h}" for h in hints]
        lines.append("")

    return "\n".join(lines).rstrip()


# --------------------------------------------------------------------------- #
# Public entry point — same contract as ncu_profile.profile_and_summarize_source
# --------------------------------------------------------------------------- #

def profile_and_summarize_source(
    kernel_source: str,
    *,
    reference_source: Optional[str] = None,
    entry_point: str = "ModelNew",
    device: int = 0,
) -> Dict[str, Any]:
    """Convenience: returns {raw_metrics, summary_text, msprof_wallclock_sec, num_kernels, error}."""
    raw, secs, error = run_msprof_profile_source(
        kernel_source,
        reference_source=reference_source,
        entry_point=entry_point,
        device=device,
    )
    return {
        "raw_metrics": raw,
        "summary_text": build_msprof_summary(raw),
        "msprof_wallclock_sec": round(secs, 2),
        "num_kernels": len(raw),
        "error": error,
    }
