---
name: add-kernel
description: Add, port or tune a standalone AMD operator, implementation or shape in sgl-amd-mono. Use for model-local dispatch, warmup, reference tests and measured schedule changes.
---

# Add a standalone AMD kernel

Read [AGENTS.md](../../../AGENTS.md) for scope, attribution and serving comparisons.
Use the existing model’s operators and tests as the starting point.

## Choose the change

| Change | Where it belongs |
| --- | --- |
| Faster compatible implementation | `sgl_amd_mono/<model>/ops/<family>/kernels/<name>.py` plus a row in the family’s table |
| New shape | Extend the same family’s table and eligibility checks |
| New public operation | Define the family entry, consumer and fallback together |
| New packing or collective semantics | Coordinate the API version, allocation and admission in both repositories |

Keep the family entry stable. A compatible variant needs no SGLang edit.
Use actual per-rank dimensions after padding. Only peer operations take a
group. Preserve the source license and identify adaptations.

## Establish correctness

1. Start with `test/kernels/<family>/<op>/reference.py`. Specify rounding,
   scale layout, accumulation order and tolerance. Share the independent
   PyTorch result with the benchmark. Use fixed reductions for deterministic
   results. Add `CASES` and `check(case)` in `cases.py` and register the family
   and op under the model’s `standalone_ops` in `scripts/ci/models.py`.
2. Add the kernel under the family’s `kernels/` and its schedule in the host
   module beside it. Name the file for what it does, not a version number.
   Prefer the existing language and helpers when they fit. Preserve explicit
   output storage, scratch lifetime, current stream and cache keys.
3. For a new selectable entry, pair `op` with `op_shapes()` and
   `op_blocker(...)`. The blocker uses the same arguments and reads only
   host metadata. For stateful operations, `prepare_op` returns a callable or
   a refusal reason before mutation. The original backend, including AITER
   when configured, must still understand the untouched tensors. Propagate
   failures after packing or writing. Check collective agreement before IPC.
4. Exercise unsupported layouts, gap and overlap handling, padding, output
   aliasing, numerical agreement and graph replay with refreshed inputs.
   Verify no new compilation after warmup. Cross each measured boundary in
   both directions. Check each affected producer, including any second lookup
   after quantization. Extend existing CPU and GPU suites.

From the repository root, run the CPU checks and the affected GPU cases
through the project's authorized GPU runner. For MiniMax MXFP8 use

```sh
python -m pytest -q test/unit/test_operator_conventions.py test/unit/test_minimax_m31_dispatch.py
python -m pytest -q test/kernels/test_ops.py -k gemm.mxfp8
```

## Measure before switching

Use the production selector and identical inputs. Compare against the
current path with A/A noise checks and interleaved A/B/B/A rounds. For
weight-bound operators measure reuse and a rotating working set larger
than the last-level cache. Separate eager, graph replay, packing and
compilation. Report the observed launcher and physical shape. Where the
offline CLI is available, see `tools/kernels/README.md`.

Follow the verification ladder in AGENTS.md. Use matched target hardware,
prompts and real acceptance for model checks. Compare TTFT, per-user decode
and throughput. Keep a route only for ranges that clear noise without an
accuracy regression. Report the baseline, hardware, exact commands,
measurements and skipped checks in the PR. Keep measurements from different
GPU types separate.
