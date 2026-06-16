"""Reflector: turn a :10908 eval result into targeted, actionable feedback."""

from geak.verdicts import classify_verdict, extract_error_details


HARD_RULE = ("HARD RULE: implement EVERY operator in real @triton.jit kernels. In forward() "
             "torch is allowed ONLY for plumbing (alloc/reshape/dtype/weights) — no nn.* layer "
             "calls, no F.*, no torch.matmul/conv/softmax, no `@`, no tensor compute methods. "
             "Inputs are randomized — constant-fill tricks fail correctness.")


def build_feedback(ev: dict) -> str:
    category = classify_verdict(ev)
    lines = ["Your previous `ModelNew` was evaluated by the strict Triton-only sandbox:"]
    lines.append(f"- compiled: {ev.get('compiled')}")
    lines.append(f"- correct: {ev.get('correct')}")
    decoy = ev.get("decoy_kernel")
    lines.append(f"- pure-Triton (not decoy): {(not decoy) if decoy is not None else None}")
    lines.append(f"- speedup vs pytorch: {ev.get('speedup')}")
    lines.append(f"- failure_category: {category}")

    if category == "static_decoy":
        lines.append("\nPURE-TRITON VIOLATIONS — replace every listed compute call with @triton.jit kernels:")
        for v in (ev.get("ast_violations") or [])[:10]:
            lines.append(f"  - {v}")
        lines.append("Do not call nn.Conv/Embedding/ModuleDict modules, F.*, torch compute, or tensor compute methods in forward().")
    elif category == "output_mismatch":
        d = extract_error_details(ev)
        lines.append("\nNUMERICAL MISMATCH — the kernel ran but computed wrong values.")
        if d:
            lines.append(f"Details: {d}")
        lines.append("Check output shape, padding, stride, dilation, masks, accumulation order, bias, activation order, and fp32/tf32 rounding.")
        if ev.get("error_message"):
            lines.append(ev["error_message"][:1600])
    elif category == "grid_limit":
        lines.append("\nASCEND GRID LIMIT — split the launch so no grid dimension exceeds 65535. Move large dimensions into another program_id axis or tile more work per program.")
        lines.append((ev.get("error_message") or "")[:1200])
    elif category == "ub_overflow":
        lines.append("\nASCEND UB OVERFLOW — reduce BLOCK sizes, accumulator footprint, or per-program tile shape. Prefer smaller BLOCK_OC/BLOCK_OW/BLOCK_K over compiler failure.")
        lines.append((ev.get("error_message") or "")[:1200])
    elif category == "cann_env_runtime":
        lines.append("\nCANN/TBE runtime failure — this may be infrastructure noise. If rewriting, avoid unusual torch_npu precision mode calls and keep kernels simple.")
        lines.append((ev.get("error_message") or "")[:1200])
    elif category == "remote_timeout_or_disconnect":
        lines.append("\nREMOTE INFRA FAILURE — the evaluator did not return a candidate verdict. Keep the candidate logic stable; this failure is not proof the kernel math is wrong.")
        lines.append((ev.get("error_message") or "")[:1200])
    elif category in {"compile_error", "runtime_error"}:
        lines.append("\nCOMPILE/RUNTIME ERROR — fix this first:")
        lines.append((ev.get("error_message") or "")[:1800])
    elif ev.get("correct") is False and ev.get("diff"):
        d = ev["diff"]
        lines.append(f"\nNUMERICAL MISMATCH: max_abs_err={d.get('max_abs_err')}, "
                     f"n_mismatch={d.get('n_mismatch')} (frac {d.get('frac_mismatch')}), "
                     f"first_bad_index={d.get('first_bad_index')}. Your kernel computes the wrong "
                     "values — check indexing/masking/accumulation around that region.")
    elif ev.get("correct") is False and ev.get("error_message"):
        lines.append(f"\nERROR: {ev['error_message'][:1200]}")

    lines.append(f"\nReturn a corrected, complete `class ModelNew` in one ```python block. {HARD_RULE}")
    return "\n".join(lines)
