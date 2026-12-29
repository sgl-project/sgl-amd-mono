---
name: add-kernel
description: Add or tune an operator in a Mono model forward. Use for local dispatch, graph warmup, peer communication, independent references and serving comparisons.
---

# Add a kernel to a model forward

Read [AGENTS.md](../../../AGENTS.md) and the
[MiniMax example](../../../docs/operator-api.md). Find the factory by name
under `sgl_amd_mono/<model>/ops/` or `ops/comm/` for peer communication.

1. Trace the serving caller, handle, fallback and all shared consumers.
   Reuse the factory for another implementation. A new operation needs a
   named file, a `prepare` factory and a caller inside Mono. Register only
   model specs with SGLang.
2. Start with an independent reference. Specify input and output layouts,
   accumulation order, scales and tolerance. Put shared cases in
   `test/kernels/<family>/<op>/{cases,reference}.py`. For a standalone
   test, add its file to the model's `kernel_tests` in `scripts/ci/models.py`.
3. Check unsupported metadata and aliasing before writing. An unavailable
   factory returns a reason before changing storage. Keep the ordinary
   backend only where its layout still works. Coordinate all ranks before
   any peer operation. Preserve source attribution for adaptations.
4. Keep selection local. Include all compile parameters and builder sources
   in the cache key. Warm every launch variant before capture. Check both
   sides of each dispatch boundary, chunk tails and reload during replay.
   For collectives, check rank order, bounded waits and slot reuse.
5. Run the model's CPU tests and the affected GPU cases. For MiniMax,
   run the following from the repository root, with GPU tests in an
   authorized allocation.

```sh
python -m pytest -q test/unit/test_minimax_m31*.py
python -m pytest -q test/kernels/test_minimax_m31_concat_linear.py
python -m pytest -q test/kernels/test_ops.py -k concat_bf16
```

6. Compare the old and new implementations on the same device with
   alternating runs. Include their callers in a matched serving comparison.
   Separate tracing from timing, native accuracy from simulated acceptance
   and each GPU model's results. Report pins, settings, deltas, uncertainty
   and failures. Keep the old dispatch when the gain is within noise.
