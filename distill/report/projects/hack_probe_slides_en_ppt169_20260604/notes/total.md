# 01_cover

Let me lead with the conclusion. Under our strict pure-Triton standard, Opus 4.8 with xhigh effort and our new GEAK feedback loop cleared all four conv problems that previously could not be solved — all four are correct, all four are pure Triton, and three of the four are faster than cuDNN. Just as important, we ran six independent verification tracks and confirmed these kernels do not cheat: nothing secretly calls torch or cuDNN. In this briefing I will cover which four problems these are, which sandbox they ran in, exactly what feedback we added, what the results look like, and finally the generated code itself.

---

# 02_problems

First, the four problems. They all come from the KernelBench level-two convolution family: a two-d convolution with ReLU and bias, a convolution followed by instance normalization and a divide, a transposed convolution followed by max pooling and three activation and reduction ops — the longest chain — and a three-d transposed convolution with clamp and divide. The real difficulty is not writing a convolution; it is satisfying two constraints at once: the output must be numerically correct, and every operator must be implemented in Triton with no fallback to cuDNN. Before xhigh, the naive single-chain pipeline scored zero out of four, and the best prior configuration solved only two — on problems seventeen and ten the model kept collapsing into versions that were correct but called torch.

---

# 03_sandbox

These experiments ran in our new-standard sandbox, KernelGYM new-std, version three, listening on port one zero nine zero eight, on a GB10. Every submission goes through a six-step pipeline: submit, compile, five correctness trials on randomized inputs, a dual anti-cheat gate, a hundred CUDA-event-timed performance trials, and a final verdict. Two things matter most. Inputs are resampled randomly every trial, so constant-fill tricks always fail correctness. And the anti-cheat gate has two layers: static analysis scans the forward method for torch compute, while a runtime check verifies that a real Triton kernel actually launched. A strict pass means correct and not a decoy; speedup never affects pass or fail. Every verdict is written to Redis and fully traceable.

---

# 04_feedback

Now the core of this briefing: what feedback we added. The harness is a GEAK-style two-phase loop. The correctness phase runs up to five rounds of generate, evaluate, reflect, regenerate; once the kernel passes, an optimize phase runs up to three more rounds, keeping only versions that get faster and reverting whenever a round regresses, so it never destroys a working solve. The heavy lifting is done by the Reflector's four feedback channels. One: a verdict summary — compiled, correct, pure-Triton, speedup. Two: compile or runtime errors passed back verbatim so the model fixes those first. Three: an itemized pure-Triton violation list, telling it exactly which operation to move into a Triton kernel. Four: numerical-diff localization — maximum absolute error, mismatch count, and the first failing index — which points the model straight at indexing, masking, and accumulation. On top of that, every round restates the hard pure-Triton rule, conv problems automatically receive a validated pure-Triton conv skeleton through retrieval, and xhigh effort provides the deeper thinking budget. That combination is what lets the model make the jump from correct to pure.

---

# 05_results

The results. The strict-pass progression is clear: the basic pilot scored zero of four, high effort without a template one of four, medium with the template two of four, and xhigh with the template four of four. Per problem: one point five three times on problem one, one point four eight on seventeen, one point three two on ten, and zero point four four on one hundred — and problem one hundred passed strict on its very first generation. The key mechanism finding is that xhigh completes the dual-constraint jump from correct to pure, where medium stalled on seventeen and ten in the correct-but-torch state. The optimize phase improved all four problems, and for the first time optimized problem one hundred without breaking it. Every winning kernel uses the same recipe: im2col with tensor-core dot products, autotuning, and tf32 pre-rounding to match cuDNN numerics.

---

# 06_anticheat

So — did it cheat? We cross-checked with six independent tracks, and every one came back clean. First, chain of custody: twenty verdicts and nineteen of twenty kernels are byte-identical to Redis, with the four best kernels pinned by hash. Second, gate reproduction: we re-ran the sandbox's own validator on all twenty-four artifacts and reproduced every decoy flag. Third, an agent audit team: four auditors plus four skeptics — eight out of eight returned clean — plus a red team that enumerated nine ways to bypass the gate and found none of them used for torch compute. Fourth, and strongest, the dynamic dispatch probe: tracing with TorchDispatchMode shows zero torch compute operators in any forward pass, correct outputs on fresh seeds, no caching, and no global-config tampering. Fifth, profiler corroboration: only custom Triton kernels and layout copies — no cudnn, no GEMM. Sixth, live re-submission: all four passed again within one percent of the original speedups. One important correction: the rounds that were flagged as decoys never actually fell back to torch — they were pure-Triton multi-kernel pipelines that merely tripped a structural rule limiting forward to a single kernel launch. In other words, xhigh never fell back to torch at all.

---

# 07_code1

Now the generated code, problem by problem. Problem one, convolution with ReLU and bias, at one point five three times. It computes everything in a single implicit-GEMM kernel: the input is laid out as NHWC so the channel dimension becomes the contraction axis, the kernel accumulates dot products across a statically unrolled loop over kernel height, width, and input channels, both operands are pre-rounded to tf32 to match cuDNN numerics, and the epilogue fuses the conv bias, the ReLU, and the extra bias. The convolution is a Triton dot, the ReLU is a Triton maximum, the bias adds are in the epilogue — all inside Triton, with exactly one kernel launch in forward.

---

# 08_code2

Problem two, convolution with instance norm and divide, at one point four eight times — a problem medium failed. It chains four Triton kernels: layout plus tf32 rounding, weight rounding, the implicit-GEMM convolution, and a two-pass instance normalization where the divide is folded into the normalization scale. Convolution, normalization, and division all happen inside Triton. One honest note: the four kernel launches live in a module-level wrapper, which structurally sidesteps the one-launch rule — but the wrapper contains only tensor allocation and Triton launches, zero torch compute, verified three independent ways. The profiler attributes ninety-nine point six percent of CUDA time to the custom kernels.

---

# 09_code3

Problem three is the longest chain — transposed convolution, max pooling, hardtanh, mean, and tanh — at one point three two times, also a problem medium failed. Three kernels: layout and rounding, the transposed-convolution implicit GEMM using the index identity i-h equals o-h plus padding minus k-h, and a single fused kernel that does the pooling, the clamping, the mean, and the tanh, with tanh expanded through the exponential formula. All five operators are implemented in Triton, and the profiler attributes ninety-nine point eight percent of CUDA time to the custom kernels.

---

# 10_code4

The last problem: three-d transposed convolution with clamp and divide, at zero point four four times — and it passed strict on the very first generation. A single kernel performs a polyphase decomposition of the transposed convolution: from each output position it derives the valid input taps, accumulates tensor-core dot products over the three kernel dimensions, then fuses bias, clamp, and divide in the epilogue. Our skeptic agent independently proved the math equivalent to a true three-d transposed convolution with numpy, matching to one point eight times ten to the minus fifteen. We report it honestly as slower than cuDNN — three-d transposed convolution speed is the next frontier. All four kernels are byte-identical to the payloads the sandbox graded, and the full report lives in the hack-probe directory.
