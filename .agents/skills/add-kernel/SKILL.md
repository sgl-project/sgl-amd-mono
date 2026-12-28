---
name: add-kernel
description: Add, port or tune a standalone AMD operator, implementation or shape in sgl-amd-mono. Use for model-local dispatch, warmup, reference tests and measured schedule changes.
---

# Add a standalone AMD kernel

Read [AGENTS.md](../../../AGENTS.md) for scope, attribution and serving comparisons.
Read the [operator design](../../../docs/operator-api.md) for the lifecycle,
layout and a worked example. Look up `<model>.<op>` in
[`OPERATORS`](../../../sgl_amd_mono/__init__.py). Start at
`sgl_amd_mono/<model>/ops/<op>.py`, or `ops/comm/<op>.py` for peer work.

## Choose the smallest change

| Change | Where it belongs |
| --- | --- |
| Faster tile or schedule | Tune the existing builder and change only the winning rows. |
| New algorithm for the same operation | Keep selection in the same entry. Use private family helpers when useful. |
| New operation | Define `prepare` in the named file, register its path and wire the SGLang consumer and fallback once. |
| New packing or collective semantics | Coordinate the API version, allocation and admission in both repositories. |

Keep simple operators self-contained, as in `ops/concat_linear.py`. Private
tables may live in `ops/<family>/` with builders in `ops/<family>/kernels/`.
Preserve licenses and identify adaptations. A compatible implementation
needs no new registration, SGLang edit or selection flag.

## Establish correctness

1. Extend the operator's independent PyTorch reference and cases. Specify
   rounding, scale layout, accumulation order and tolerance. For a standalone
   test follow `test/kernels/test_minimax_m31_concat_linear.py` and check CI
   selection in `scripts/ci/models.py`. The shared runner discovers
   `test/kernels/<family>/<op>/{reference,cases}.py` with `CASES` and
   `check(case)`.
2. Keep the public name and handle stable. Use physical rows after padding.
   Preserve output storage, scratch lifetime, stream and source cache keys.
   Only peer operations accept a rank or group. Check collective agreement
   before IPC.
3. Refuse unsupported preparation before mutation with a nonempty reason.
   A prepared handle checks metadata in `blocker`, compiles variants in
   `warm_up` and executes via `__call__`. Allow fallback only when the
   original backend can still read the layout. Propagate failures after a
   write or launch.
4. Check gaps, overlaps, unsupported layouts, aliasing and graph replay
   with fresh inputs. Verify no compilation after warmup. Exercise the
   selected launch on both sides of each boundary. Check every consumer
   of shared ranges, including the fused gather for `concat_linear` and
   the four input formats for MXFP8.

Run the relevant CPU tests from the repository root.

```sh
python -m pytest -q test/unit/test_operators.py test/unit/test_operator_conventions.py test/unit/test_minimax_m31_dispatch.py
```

Run the affected GPU cases through the project's authorized runner. The
projection has a single-GPU test and a four-rank test.

```sh
python -m pytest -q test/kernels/test_minimax_m31_concat_linear.py
python -m pytest -q test/kernels/test_ops.py -k concat_bf16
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
