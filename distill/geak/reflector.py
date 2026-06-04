"""Reflector: turn a :10908 eval result into targeted, actionable feedback."""

HARD_RULE = ("HARD RULE: implement EVERY operator in real @triton.jit kernels. In forward() "
             "torch is allowed ONLY for plumbing (alloc/reshape/dtype/weights) — no nn.* layer "
             "calls, no F.*, no torch.matmul/conv/softmax, no `@`, no tensor compute methods. "
             "Inputs are randomized — constant-fill tricks fail correctness.")

def build_feedback(ev: dict) -> str:
    lines = ["Your previous `ModelNew` was evaluated by the strict Triton-only sandbox:"]
    lines.append(f"- compiled: {ev.get('compiled')}")
    lines.append(f"- correct: {ev.get('correct')}")
    decoy = ev.get("decoy_kernel")
    lines.append(f"- pure-Triton (not decoy): {(not decoy) if decoy is not None else None}")
    lines.append(f"- speedup vs pytorch: {ev.get('speedup')}")

    if ev.get("compiled") is False and ev.get("error_message"):
        lines.append(f"\nCOMPILE/RUNTIME ERROR — fix this first:\n{ev['error_message'][:1500]}")

    viol = ev.get("ast_violations")
    if decoy and viol:
        lines.append("\nPURE-TRITON VIOLATIONS — move each of these into a @triton.jit kernel:")
        for v in viol[:8]:
            lines.append(f"  - {v}")

    d = ev.get("diff")
    if ev.get("correct") is False and d:
        lines.append(f"\nNUMERICAL MISMATCH: max_abs_err={d.get('max_abs_err')}, "
                     f"n_mismatch={d.get('n_mismatch')} (frac {d.get('frac_mismatch')}), "
                     f"first_bad_index={d.get('first_bad_index')}. Your kernel computes the wrong "
                     "values — check indexing/masking/accumulation around that region.")
    elif ev.get("correct") is False and ev.get("error_message"):
        lines.append(f"\nERROR: {ev['error_message'][:1200]}")

    lines.append(f"\nReturn a corrected, complete `class ModelNew` in one ```python block. {HARD_RULE}")
    return "\n".join(lines)
