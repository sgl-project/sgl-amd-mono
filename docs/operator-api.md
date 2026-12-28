# Standalone AMD operators in SGLang and Mono

**Operator API v3.0** · [Contract](../sgl_amd_mono/common/operators.py) · [Registry](../sgl_amd_mono/__init__.py) · [Contributor guide](../.agents/skills/add-kernel/SKILL.md)

SGLang decides how to shard a model and when to call an operation. Mono chooses
the implementation for the tensors on each GPU. A faster implementation of the
same operation requires zero SGLang changes.

## Find an operator

Split the public name at the dot. For `minimax_m31.concat_linear`, start at
[`minimax_m31/ops/concat_linear.py`](../sgl_amd_mono/minimax_m31/ops/concat_linear.py).
An operation that exchanges data across ranks lives under `comm/`, as in
[`comm/concat_gather.py`](../sgl_amd_mono/minimax_m31/ops/comm/concat_gather.py).

```text
sgl_amd_mono/
  common/operators.py                  Prepared, Rows, lookup, gap
  minimax_m31/
    spec.py                            whole-layer plugin
    ops/
      concat_linear.py                 local projection, schedule and builders
      mxfp8_linear.py                  local projection over packed weights
      mxfp4_moe.py                     local expert execution
      sparse_attention.py              local attention
      comm/concat_gather.py            peer reduction and gather
      gemm/tables.py                   private schedules
      gemm/kernels/                    private builders
      common/                          helpers shared within MiniMax
```

Each public entry defines `prepare` directly. Keep small implementations in
that file. Larger operators can share private helpers, schedules and device
code within the model. New tiles and algorithms stay behind the same name.
The library registers explicit factory paths through `sglang.srt.plugins`.
Discovery does not scan directories or import device builders.

## Load and call

The [SGLang registry](https://github.com/sgl-project/sglang/pull/61095) checks the
API major version, minimum minor version and GPU architecture before importing
a factory. A factory returns a prepared handle or a nonempty refusal reason.
The caller owns the handle and warms it before graph capture.

```python
# At model load, for a projection with an available ordinary implementation.
from sglang.kernels.plugin_kernels.amd import operators

op = operators.prepare("minimax_m31.concat_linear", weight)
if isinstance(op, str):
    project = original_projection
else:
    op.warm_up()
    project = op

# The forward pass reuses the handle for compatible inputs.
local_hidden = project(taps)
```

The [MiniMax integration](https://github.com/sgl-project/sglang/pull/61126)
checks required operators together before converting weights. Local
implementations use tensor shape, dtype, layout, padded rows and execution
mode. Only communication operators take a rank or process group.

MI350X and MI355X use the same gfx950 implementations and schedules. Select
by ISA and tensor requirements. Keep product names in measurement records.
Test on the deployment hardware before making a performance claim.

| Decision | Safe behavior |
| --- | --- |
| A required route is unavailable before packing | Keep the original layout and the ordinary SGLang backend, including AITER when applicable. |
| An optional operation declines | Use a compatible alternative before writing. The draft reader can reuse the same FP8 pages. |
| `blocker(...)` reports incompatible inputs | Inspect host metadata only. Fall back only if the alternative accepts the current layout and no writes occurred. |
| A factory raises, a launch fails or converted weights cannot be consumed | Propagate the error. Reload the checkpoint to restore the original layout. |

For the current MiniMax TP4 integration, use
`SGLANG_ENABLE_AMD_MONO_RUNTIME_M31_OPTIMIZATION=1` and `SGLANG_USE_AITER=1`.
Leave `--enable-amd-monokernel` off. The whole-layer path uses different
weight layouts. The registry logs preparation and explicit refusals. Callers
own runtime eligibility decisions.

## Tune one implementation

The DSpark projection computes `cat(taps, -1) @ weight.T` from five BF16
tensors of shape `[M, 6144]` and a local weight of shape `[1536, 30720]`.
It avoids the temporary concatenation. Split-K panels accumulate in FP32 and
are reduced in a fixed order before rounding once to BF16.

1. Measure the physical row counts observed at the projection. AgentX
   concurrency alone cannot determine the launch shape.
2. Compare the incumbent with a candidate configuration of `build_gemm`.
   Keep the reduction order fixed. If only rows 1–16 win, split the existing
   1–56 range at 16 and retain the incumbent for 17–56. Record the reason in
   `Rows.source` and the measurements in the PR.
3. Check 1, 16, 17, 56, 57 and a multi-chunk case such as 2065. Verify the
   chosen launcher, reference output, strides, alias rejection, weight reload
   and graph replay. Check the four-rank gather too. It consumes FP32 panels
   from `_partials` directly and bypasses the standalone sum.
4. Keep the change only if it beats repeat-run variation on the target
   hardware without an accuracy or serving regression. Keep MI350X and
   MI355X results separate.

The [projection test](../test/kernels/test_minimax_m31_concat_linear.py)
derives boundary inputs from the schedule. The
[gather cases](../test/kernels/gemm/concat_bf16/cases.py) exercise peer reuse.

## Shared schedules

The [MXFP8 tables](../sgl_amd_mono/minimax_m31/ops/gemm/tables.py) select
once per producer and pass the selection through quantization. Independent
lookup keys can share ranges. For N=6144 and K=2048, the row-major table
inherits BF16 rows from 513, the prequantized table inherits them from 33,
and deferred reduction shares the prequantized table.

For a BF16-only change at 513–640, preserve the incumbent ranges for the
other producers before applying the BF16 override. Check the actual resolved
tables and observed launches at 512, 513, 640 and 641 in eager and graph
modes, including a padded input. The
[dispatch tests](../test/unit/test_minimax_m31_dispatch.py) also exercise
individual route overrides. No speedup is assumed for this example.
