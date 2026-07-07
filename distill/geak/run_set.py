"""Run the GEAK-style loop over a problem set (default: first 20 of problems/problems_L2_100.jsonl,
the same set the basic pilot used) on the :10908 new-standard sandbox. Strict standard unchanged.
Resumable via --skip-done. Routes Opus through the local claude server (:8001 via OPUS_URL)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opus_client import ask_opus
from geak.eval_client import evaluate
from geak.rag import classify_reference_code, retrieve
from geak.geak_loop import run_problem

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)

# Strict Triton-only system prompt (same rule as the basic pilot; the standard is enforced by :10908).
SYSTEM = (
    "You are an expert Triton-Ascend NPU kernel engineer. Output one complete runnable Python file "
    "in a single ```python block, last thing in your reply. The optimized module MUST be `class ModelNew` "
    "with the same constructor/forward signature plus get_inputs()/get_init_inputs(). HARD RULE: implement "
    "EVERY compute operator in real @triton.jit kernels. In forward you may use torch ONLY for plumbing: "
    "allocation, shape reads, dtype/device plumbing, reshape/view/permute, and reading weights/bias. "
    "Forbidden compute: no executing nn.Conv/nn.Linear/nn.Embedding or other nn.Module submodules for compute, "
    "no ModuleDict execution loop, no Python for/while loops over tensor data or output elements; loops are allowed "
    "only for static launch/module wiring. Module scaffolding such as class inheritance and super().__init__() is allowed. "
    "no F.*, no torch.relu/abs/clamp/matmul/conv/softmax/sum/mean/max/tanh, no `@`, and no tensor compute "
    "methods such as .sum/.mean/.max/.relu/.abs/.clamp. For Conv1d/2d/3d, exactly handle stride, padding, "
    "dilation, bias, output shape, masks, and activation order. CONV (Ascend) — DEFAULT to a per-tap rank-1 "
    "vector FMA: acc = tl.zeros(..., tl.float32) then loop the K=IC*KH*KW taps doing acc += w[:, None] * "
    "x[None, :]; use a FOLDED launch grid (e.g. grid=(N*OH,) or (N, cdiv(OC,BLOCK))) so NO grid dim exceeds "
    "65535. This always runs. Padding: mask lanes with other=0.0 AND clamp addresses via "
    "tl.where(in_bounds, idx, 0) — a ~95% pass_rate is a BOUNDARY/padding bug. Do NOT use tl.dot for large "
    "conv2d/conv3d: fp32 tl.dot is emulated on the Cube and TIMES OUT (507014). tl.dot is only worthwhile for "
    "small conv1d, and then it MUST pass input_precision='ieee' (default downcasts to fp16 → ~37% pass_rate). "
    "For Embedding, use a Triton gather kernel. "
    "For ModuleDict, unroll known modules and pass their weights through Triton wrappers. Ascend constraints: "
    "keep each launch grid dimension below 65536 (fold dims into one grid axis if needed); the Unified Buffer "
    "is ~192KB per core, so each program's LIVE tiles (fp32 acc + loaded tiles) must fit — keep BLOCK_M*BLOCK_N "
    "<= ~4096 (e.g. 64x64) and tile the K/spatial loop; on UB overflow, halve the block sizes. Before returning code, self-audit: no forbidden compute remains; every reference operator is "
    "implemented by Triton or a fused Triton epilogue; masks cover padding and tails; grid dimensions are safe. "
    "Inputs are randomized, so constant-fill tricks fail correctness."
)


def ask_fn(messages):
    # 300s inactivity gap; hard_cap raised 1200->3600s (60 min) so a model that is
    # STILL actively outputting a long kernel can finish instead of being cut at 20 min;
    # retries=0 so a full-length timeout isn't redone (a 60-min stall won't be helped by
    # an identical retry). Fast GEMM/Matmul calls finish in minutes, unaffected.
    return ask_opus(messages, inactivity_timeout=600, hard_cap=3600, retries=0)


def make_eval_fn():
    """Pick the eval backend: default = local GPU sandbox (:10908);
    EVAL_BACKEND=npu_remote = remote NPU sandbox via the queue relay."""
    if os.environ.get("EVAL_BACKEND") == "npu_remote":
        from geak.remote_eval_client import RemoteEvalClient
        client = RemoteEvalClient(
            host_id=os.environ.get("RELAY_HOST_ID", ""),
            server_id=os.environ.get("RELAY_SERVER_ID", ""),
        )

        def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
            return client.evaluate(ref, code, task_id, entry_point, reference_backend)
        return eval_fn

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return evaluate(ref, code, task_id, entry_point, reference_backend)
    return eval_fn


def make_trace_context(problem, skill_version):
    op_signature = list(problem.get("op_signature") or
                        classify_reference_code(problem.get("reference_code", "")))
    return {
        "core_skill_version": skill_version,
        "static_snippets": [],
        "tool_queries": [],
        "files_read": [],
        "op_signature": op_signature,
    }


def add_args(parser):
    parser.add_argument("--problems", default=os.path.join(EXP, "problems", "problems_L2_100.jsonl"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--out-dir", default="results/geak_20")
    parser.add_argument("--goal", choices=["correct", "fast"], default="correct",
                        help="correct = stop at first strict pass; fast = keep improving the fastest strict pass")
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="total feedback-loop rounds per problem; defaults to n_correct for goal=correct, n_correct+m_optimize for goal=fast")
    parser.add_argument("--n-correct", type=int, default=5,
                        help="legacy/default round count used when --max-rounds is omitted")
    parser.add_argument("--m-optimize", type=int, default=0,
                        help="legacy extra round count used for goal=fast when --max-rounds is omitted")
    parser.add_argument("--trace-root", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--skill-version", default="triton_ascend@current")
    parser.add_argument("--teacher-backend", default=os.environ.get("GEN_BACKEND", "opus"))
    return parser


def main():
    ap = add_args(argparse.ArgumentParser())
    a = ap.parse_args()

    out = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(EXP, a.out_dir)
    os.makedirs(os.path.join(out, "transcripts"), exist_ok=True)
    probs = [json.loads(l) for l in open(a.problems) if l.strip()][:a.limit]
    done = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(out, "transcripts"))}
    max_rounds = a.max_rounds
    if max_rounds is None:
        max_rounds = a.n_correct if a.goal == "correct" else a.n_correct + a.m_optimize

    trace_recorder = None
    if a.trace_root:
        from geak.tracing import TraceRecorder
        trace_recorder = TraceRecorder(
            root=a.trace_root,
            run_id=a.run_id or os.path.basename(os.path.abspath(out)),
            teacher_backend=a.teacher_backend,
            skill_version=a.skill_version,
            problem_set=os.path.basename(a.problems),
            goal=a.goal,
            max_rounds=max_rounds,
            sandbox={"backend": os.environ.get("EVAL_BACKEND", "local_gpu")},
        )
        trace_recorder.write_manifest()
    print(f"[geak_set] {len(probs)} problems (limit={a.limit}), {len(done)} already done, "
          f"goal={a.goal} max_rounds={max_rounds} "
          f"n_correct={a.n_correct} m_optimize={a.m_optimize}", flush=True)

    eval_fn = make_eval_fn()
    for p in probs:
        name = p["name"]
        if name in done:
            print(f"=== {name} === (skip: done)", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        trace_context = make_trace_context(p, a.skill_version)
        traced_problem = dict(p)
        if not traced_problem.get("op_signature"):
            traced_problem["op_signature"] = trace_context["op_signature"]
        res = run_problem(traced_problem, ask_fn, eval_fn, retrieve,
                          n_correct=a.n_correct, m_optimize=a.m_optimize,
                          goal=a.goal, max_rounds=max_rounds, system=SYSTEM,
                          trace_recorder=trace_recorder,
                          trace_context=trace_context)
        json.dump(res, open(os.path.join(out, "transcripts", name + ".json"), "w"), indent=2)
        with open(os.path.join(out, "results.jsonl"), "a") as f:
            f.write(json.dumps({"name": name, "best": res["best"]}) + "\n")
        print(f"  best: {res['best']}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
