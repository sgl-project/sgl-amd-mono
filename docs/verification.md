# Verifying a kernel or forward change

Read this before measuring a change to kernel or forward code. [AGENTS.md](../AGENTS.md)
has the rules that apply to every change.

A result holds only for the code and inputs it was measured on. Re-measure when
either changes: a kept step can become a loss after a later change, and a win on
random token IDs can be a loss on real text.

## The verification ladder

Gate a change from the cheapest check to the most expensive, and do not skip a
rung:

| Rung | Cost | Check | Passes when |
| --- | --- | --- | --- |
| 1. Static | CPU, seconds | The unit and contract tests; the ISA of untouched variants | Every commit: the tests pass, and a TP size or width the change does not target compiles to the same ISA |
| 2. Kernel numerics | 1 GPU, minutes | The kernel tests | The raw bytes match the reference at every TP size and width, and a graph replay matches eager. Never `allclose` on a path declared bitwise |
| 3. Real prompts | GPU, minutes | Logprobs | The top-k KL against stock stays flat with generation depth |
| 4. Task scores | GPU, tens of minutes | GSM8K, all 1319 questions, paired with stock | No significant loss, and real speculative acceptance is unchanged |
| 5. Served speed | Multi-GPU, hours | End-to-end on and off | The gain exceeds the measured noise |

A change that is bitwise at rung 2 may go straight to rung 5. One that is not is
flagged until rungs 3 and 4 clear it.

## The comparison protocol

**The two arms.** The baseline is stock SGLang: the same build without
`--enable-amd-monokernel` (for a speed change, the base branch with the flag
on). The candidate is the Mono PR with the flag on.

- Use the same hardware, checkpoint, precision, TP size, server flags, requests
  and decoding parameters in both arms, on the same SGLang commit.
- Run the arms one after the other on the same box in the same session. A
  baseline measured earlier is not a baseline.
- Check that the candidate runs the path under test (the routing lines in its
  startup log) and that the baseline does not.

**Accuracy.** Compare the arms question by question; a fixed score is not the
reference. Use real model outputs and real speculative acceptance, with no
simulated acceptance: a lossy change can halve acceptance while GSM8K still
passes. Investigate any drop.

**Performance.**

- Warm both arms up the same way and keep compilation and loading out of the
  numbers. Report median time per output token per user at each concurrency the
  launches cover, and at one past the largest width.
- Interleave the arms (A B B A) and run the baseline against itself (A A) to
  measure the noise. A gain counts only if it exceeds that noise.
- Size a change by its share of the step before writing it: a kernel that is 20%
  of the step, made 1.25x faster, saves 4%. A per-launch gain in the harness
  that does not show in serving is not a gain: serving reads weights cold, and
  the step ends with the last workgroup, not the average one.
- State every measurement-only setting, such as forced acceptance, with the
  numbers. Accuracy must pass on its own, whatever the speed-up.
